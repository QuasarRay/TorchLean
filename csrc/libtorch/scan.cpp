// Exact scans on the device (`exact::scan` in `exact.h`): the prefix sums of `Tensor.cumsum` in the
// left fold and every order `blocked w`, with the bits of the fold.
//
// A rounded sum does not associate, so a prefix is not the sum of its parts' sums, and the value a
// part starts from is known only once every part before it is folded. The kernels fold each part
// from 32 candidate starts at once, the words around an estimate, and keep the 32 results in a
// table. The first part starts from the start value, a candidate of its own, and where the value a
// part ends with is a candidate of the next part, that part's end is an entry of its table; so the
// walk along the tables gives the value of the fold at each part, bit for bit, and a part whose
// start is no candidate is folded again around the value the walk came to. The walk ends once every
// part's start is a candidate. By induction over the parts each start is then the fold of the
// positions before it, whatever the step is and however the estimates were made: they decide only
// how many rounds it takes (`fold_blocked_eq_of_chain` in TorchLean/Tensor/Reduce/Chain.lean).
#include "exact.h"

#include <algorithm>
#include <string>
#include <vector>

namespace torchlean::exact {
namespace {

// A fiber, a block of the order, and accesses of 16 bytes.
constexpr char scan_prelude[] = R"CUDA(
// The entries of a fiber along the axis: position `p` is `base[p * step]`, from the first index or,
// with `reverse`, from the last.
struct Fiber {
  const Word* base;
  long long step;
  unsigned long long offset;
  __device__ Word operator[](unsigned long long p) const { return base[(long long)p * step]; }
};

__device__ inline Fiber fiberAt(const Word* x, unsigned long long f, unsigned long long n,
                                unsigned long long inner, bool reverse) {
  const unsigned long long offset =
      (f / inner) * n * inner + f % inner + (reverse ? (n - 1) * inner : 0);
  return {x + offset, reverse ? -(long long)inner : (long long)inner, offset};
}

// The chain of block `i` of `w` consecutive positions of a fiber of `n`, the last one cut at the end.
__device__ inline Word blockAt(const Fiber& x, unsigned long long i, unsigned long long w,
                               unsigned long long n) {
  const unsigned long long from = i * w, to = n - from < w ? n : from + w;
  Word acc = x[from];
  for (unsigned long long p = from + 1; p < to; ++p) acc = wordPlus(acc, x[p]);
  return acc;
}

// Sixteen bytes of consecutive words, read or written by one access at an address that is a
// multiple of 16.
#define TL_WIDE (16 / (int)sizeof(Word))
__device__ inline void readWide(const Word* from, Word* v) {
  const uint4 a = *(const uint4*)from;
  const unsigned int part[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
  for (int k = 0; k < TL_WIDE; ++k)
    v[k] = sizeof(Word) == 8 ? (Word)((unsigned long long)part[2 * k & 3] |
                                      (unsigned long long)part[(2 * k + 1) & 3] << 32)
         : sizeof(Word) == 4 ? (Word)part[k & 3] : (Word)(part[k >> 1] >> (16 * (k & 1)));
}
__device__ inline void writeWide(Word* to, const Word* v) {
  unsigned int part[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    part[k] = sizeof(Word) == 8 ? (unsigned int)((unsigned long long)v[k >> 1] >> (32 * (k & 1)))
            : sizeof(Word) == 4 ? (unsigned int)v[k]
            : (unsigned int)v[(2 * k) % TL_WIDE] | (unsigned int)v[(2 * k + 1) % TL_WIDE] << 16;
  *(uint4*)to = make_uint4(part[0], part[1], part[2], part[3]);
}
)CUDA";

// The candidates of a part and its table: the words of the format in the order of their values, the
// 32 around a center, and the folds from each of them.
constexpr char scan_tables[] = R"CUDA(
// The words of the format in the order of their values, as integers modulo 2^bits: `-0` just below
// `+0`, and the neighbours of a word are the floats next to it. `wordAt` inverts it.
__device__ inline Word keyOf(Word w) {
  const Word sign = (Word)((Word)1 << (8 * sizeof(Word) - 1));
  return w & sign ? (Word)~(Word)(w ^ sign) : w;
}
__device__ inline Word wordAt(Word k) {
  const Word sign = (Word)((Word)1 << (8 * sizeof(Word) - 1));
  return k & sign ? (Word)((Word)~k | sign) : k;
}

__device__ inline Word nearest(double r) {
#if TL_OPMATH == 1
  return wordOf64(r);
#else
  return wordOf32((float)r);
#endif
}

#define TL_MISS 0xffffffffu

// The candidate starts of a part: the 32 words around `center`, `center` itself the 17th.
__device__ inline Word candidate(Word center, unsigned int j) {
  return wordAt((Word)(keyOf(center) + (Word)j - (Word)16));
}

// A part is folded by a group of 8 threads, each from 4 of its 32 candidates. The group stages
// TL_SPAN blocks at a time in shared memory, each thread TL_SPAN / 8 of them.
#define TL_GROUPS 32
#define TL_SPAN (256 / (int)sizeof(Word))

// The values of the blocks `i + lane TL_SPAN / 8` and on, below `last`, of a thread's share.
__device__ inline void share(const Fiber& x, unsigned long long i, unsigned long long last,
                             unsigned int lane, unsigned long long w, unsigned long long n,
                             bool packed, Word* v) {
  const unsigned long long at = i + lane * (TL_SPAN / 8);
  if (packed && at + TL_SPAN / 8 <= last) {
#pragma unroll
    for (int k = 0; k < TL_SPAN / 8; k += TL_WIDE) readWide(x.base + at + k, v + k);
    return;
  }
#pragma unroll
  for (int k = 0; k < TL_SPAN / 8; ++k)
    v[k] = at + k >= last ? positiveZero() : w == 1 ? x[at + k] : blockAt(x, at + k, w, n);
}

// Every group of the block folds the blocks `first` to `last - 1` of its fiber (none when they are
// equal) from the candidates of `center`, thread `lane` from `lane + 8 k` for `k < 4`, and writes the
// 32 values after each `c` blocks, a multiple of TL_SPAN, and at the end. No group has more than
// `most` blocks.
__device__ inline void tabulate(const Fiber& x, Word center, Word* staged, unsigned int lane,
                                Word* table, unsigned long long first, unsigned long long last,
                                unsigned long long most, unsigned long long c,
                                unsigned long long w, unsigned long long n) {
  Word acc[4], next[TL_SPAN / 8];
#pragma unroll
  for (unsigned int k = 0; k < 4; ++k) acc[k] = candidate(center, lane + 8 * k);
  const bool packed = w == 1 && x.step == 1 && ((unsigned long long)(x.base + first) & 15) == 0;
  share(x, first, last, lane, w, n, packed, next);
  for (unsigned long long done = 0; done < most; done += TL_SPAN) {
    const unsigned long long i = first + done;
#pragma unroll
    for (int k = 0; k < TL_SPAN / 8; ++k) staged[lane * (TL_SPAN / 8) + k] = next[k];
    share(x, i + TL_SPAN, last, lane, w, n, packed, next);
    __syncthreads();
    if (i < last) {
      const unsigned int held = last - i < TL_SPAN ? (unsigned int)(last - i) : TL_SPAN;
      unsigned int j = 0;
      for (; j + 8 <= held; j += 8) {
        Word v[8];
#pragma unroll
        for (unsigned int u = 0; u < 8; ++u) v[u] = staged[j + u];
#pragma unroll
        for (unsigned int u = 0; u < 8; ++u)
#pragma unroll
          for (unsigned int k = 0; k < 4; ++k) acc[k] = wordPlus(acc[k], v[u]);
      }
      for (; j < held; ++j)
#pragma unroll
        for (unsigned int k = 0; k < 4; ++k) acc[k] = wordPlus(acc[k], staged[j]);
      if (i + held == last || (done + TL_SPAN) % c == 0) {
#pragma unroll
        for (unsigned int k = 0; k < 4; ++k) table[done / c * 32 + lane + 8 * k] = acc[k];
      }
    }
    __syncthreads();
  }
}
)CUDA";

// The sum of each part of `span` positions in binary64, an estimate, by 32 threads a part.
constexpr char scan_estimate[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* x, double* sums, unsigned long long n, unsigned long long inner,
    unsigned long long fibers, unsigned long long span, unsigned long long chunks,
    unsigned long long reverse) {
  __shared__ double part[256];
  const unsigned int group = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned long long t = (unsigned long long)blockIdx.x * 8 + group;
  double acc = 0.0;
  if (t < fibers * chunks) {
    const Fiber from = fiberAt(x, t % fibers, n, inner, reverse != 0);
    const unsigned long long start = t / fibers * span, end = n - start < span ? n : start + span;
    for (unsigned long long p = start + lane; p < end; p += 256) {
      Word v[8];
#pragma unroll
      for (unsigned int k = 0; k < 8; ++k) v[k] = p + 32 * k < end ? from[p + 32 * k] : positiveZero();
#pragma unroll
      for (unsigned int k = 0; k < 8; ++k) acc += valueOf(v[k]);
    }
  }
  part[threadIdx.x] = acc;
  __syncthreads();
  for (unsigned int k = 16; k != 0; k >>= 1) {
    if (lane < k) part[threadIdx.x] += part[threadIdx.x + k];
    __syncthreads();
  }
  if (lane == 0 && t < fibers * chunks) sums[t] = part[threadIdx.x];
}
)CUDA";

// The center of each part, the word nearest the estimates' sum over the parts before it and `+0` at
// the first part, one CUDA block a fiber; every part is marked to be folded.
constexpr char scan_guess[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const double* sums, Word* centers, unsigned int* chosen, unsigned int* settled, unsigned long long fibers,
    unsigned long long parts) {
  __shared__ double part[256];
  const unsigned long long f = blockIdx.x;
  if (f >= fibers) return;
  if (threadIdx.x == 0) settled[f] = 0;
  const unsigned long long q = (parts + 255) / 256, first = threadIdx.x * q;
  const unsigned long long last = first + q < parts ? first + q : parts;
  double acc = 0.0;
  for (unsigned long long b = first; b < last; ++b) acc += sums[b * fibers + f];
  part[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    double sum = 0.0;
    for (unsigned int k = 0; k < 256; ++k) {
      const double next = sum + part[k];
      part[k] = sum;
      sum = next;
    }
  }
  __syncthreads();
  acc = part[threadIdx.x];
  for (unsigned long long b = first; b < last; ++b) {
    centers[b * fibers + f] = b == 0 ? positiveZero() : nearest(acc);
    chosen[b * fibers + f] = TL_MISS;
    acc += sums[b * fibers + f];
  }
}
)CUDA";

// The tables of the marked parts, 32 parts a CUDA block.
constexpr char scan_table[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* x, const Word* centers, const unsigned int* chosen, Word* tables,
    unsigned long long n, unsigned long long inner, unsigned long long fibers, unsigned long long w,
    unsigned long long c, unsigned long long steps, unsigned long long parts,
    unsigned long long reverse) {
  __shared__ Word staged[TL_GROUPS][TL_SPAN];
  __shared__ bool any;
  const unsigned int group = threadIdx.x / 8;
  const unsigned long long t = (unsigned long long)blockIdx.x * TL_GROUPS + group;
  const bool live = t < fibers * parts && chosen[t] == TL_MISS;
  any = false;
  __syncthreads();
  if (live) any = true;
  __syncthreads();
  if (!any) return;
  const unsigned long long blocks = (n + w - 1) / w, first = live ? t / fibers * c * steps : 0;
  const unsigned long long last = !live ? 0 : blocks - first < c * steps ? blocks : first + c * steps;
  tabulate(fiberAt(x, live ? t % fibers : 0, n, inner, reverse != 0),
           live ? centers[t] : positiveZero(), staged[group], threadIdx.x % 8,
           tables + t * steps * 32, first, last, c * steps, c, w, n);
}
)CUDA";

// The walk of each fiber along its parts' tables, one CUDA block a fiber: `chosen` is the candidate
// each part starts from, or the mark that its start is none, with that start (about it, past an
// earlier mark) as its new center. Eight groups of 32 threads walk an eighth of the parts each, first
// from the 32 candidates of its first part, then, once the groups' walks are chained, from its start.
// With `finish` the block folds the marked parts again itself until none is marked: the first marked
// part of a walk starts from its true start, which is then its center, so each round marks fewer
// parts from the left. Without it the block does so only for a few short parts.
constexpr char scan_resolve[] = R"CUDA(
// The longest part, in blocks, whose misses the fiber's block folds again before the last round.
#define TL_REDO 2048
extern "C" __global__ void torchlean_kernel(
    const Word* x, Word* centers, unsigned int* chosen, Word* tables, unsigned long long n,
    unsigned long long inner, unsigned long long fibers, unsigned long long w, unsigned long long c,
    unsigned long long steps, unsigned long long parts, unsigned long long reverse,
    unsigned long long finish, unsigned int* settled) {
  __shared__ Word end[8][16][32], ends[8][32], starts[8];
  __shared__ unsigned int misses[8];
  __shared__ bool any;
  const unsigned long long f = blockIdx.x;
  if (f >= fibers || settled[f] != 0) return;
  const unsigned int group = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned long long blocks = (n + w - 1) / w, q = (parts + 7) / 8;
  const unsigned long long first = group * q < parts ? group * q : parts;
  const unsigned long long last = first + q < parts ? first + q : parts;
  // The values the last part's table has.
  const unsigned long long tail = (blocks - (parts - 1) * c * steps + c - 1) / c;
  // The value after the parts `first` to `last - 1` from `acc`, by their tables where the value
  // before a part is a candidate of it, and else about that. The group stages the ends of 16 parts
  // at a time in shared memory.
  const auto walk = [&](Word acc, bool record) {
    unsigned int lost = 0;
    for (unsigned long long from = group * q, stage = 0; stage < q; from += 16, stage += 16) {
      Word staged[16], middle[16];
#pragma unroll
      for (unsigned int i = 0; i < 16; ++i) {
        const unsigned long long k = from + i, t = k * fibers + f;
        const bool live = stage + i < q && k < parts;
        middle[i] = live ? centers[t] : positiveZero();
        staged[i] = live ? tables[(t * steps + (k + 1 == parts ? tail : steps) - 1) * 32 + lane]
                         : positiveZero();
      }
#pragma unroll
      for (unsigned int i = 0; i < 16; ++i) end[group][i][lane] = staged[i];
      __syncthreads();
#pragma unroll
      for (unsigned int i = 0; i < 16; ++i) {
        const unsigned long long k = from + i, t = k * fibers + f;
        if (stage + i >= q || k >= parts) break;
        const Word d = (Word)(keyOf(acc) - keyOf(middle[i]) + (Word)16);
        if (d < 32) {
          if (record && lane == 0) chosen[t] = (unsigned int)d;
          acc = end[group][i][d];
        } else {
          if (record && lane == 0) { chosen[t] = TL_MISS; centers[t] = acc; }
          ++lost;
          acc = nearest(valueOf(end[group][i][16]) + (valueOf(acc) - valueOf(middle[i])));
        }
      }
      __syncthreads();
    }
    if (record && lane == 0) misses[group] = lost;
    return acc;
  };
  for (unsigned int round = 0;; ++round) {
    const Word center = first < last ? centers[first * fibers + f] : positiveZero();
    ends[group][lane] = walk(candidate(center, lane), false);
    if (lane == 0) starts[group] = center;
    __syncthreads();
    if (threadIdx.x == 0) {
      Word acc = positiveZero();
      for (unsigned int g = 0; g < 8; ++g) {
        const Word middle = starts[g];
        const Word d = (Word)(keyOf(acc) - keyOf(middle) + (Word)16);
        starts[g] = acc;
        acc = d < 32 ? ends[g][d]
                     : nearest(valueOf(ends[g][16]) + (valueOf(acc) - valueOf(middle)));
      }
    }
    __syncthreads();
    // Every lane walks the same values.
    walk(starts[group], true);
    __syncthreads();
    unsigned int total = 0;
    for (unsigned int g = 0; g < 8; ++g) total += misses[g];
    if (total == 0 && threadIdx.x == 0) settled[f] = 1;
    if (total == 0 || (finish == 0 && (total > TL_GROUPS || c * steps > TL_REDO))) return;
    // The centers of the missed parts are the values before them; their tables again, part `k` by
    // the group `k % 32` of 8 threads.
    for (unsigned long long from = 0; from < parts; from += TL_GROUPS) {
      const unsigned long long k = from + threadIdx.x / 8, t = k * fibers + f;
      const bool live = k < parts && chosen[t] == TL_MISS;
      any = false;
      __syncthreads();
      if (live) any = true;
      __syncthreads();
      // A copy of its own for each thread, before a group of the next round changes it.
      const bool some = any;
      __syncthreads();
      if (!some) continue;
      const unsigned long long start = live ? k * c * steps : 0;
      const unsigned long long stop =
          !live ? 0 : blocks - start < c * steps ? blocks : start + c * steps;
      tabulate(fiberAt(x, f, n, inner, reverse != 0), live ? centers[t] : positiveZero(),
               end[0][0] + threadIdx.x / 8 * TL_SPAN, threadIdx.x % 8, tables + t * steps * 32,
               start, stop, c * steps, c, w, n);
    }
    __syncthreads();
  }
}
)CUDA";

// The entries of a scan: thread `t` folds the `c` blocks from block `b c` of its fiber, from the value
// before them, the start value at `b = 0` and else an entry of a part's table or a part's start, and
// writes each prefix. With one run of blocks a fiber it is the scan itself, one thread a fiber.
constexpr char scan_entries[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* x, const unsigned int* chosen, const Word* centers, const Word* tables, Word* y,
    unsigned long long n, unsigned long long inner, unsigned long long fibers, unsigned long long w,
    unsigned long long c, unsigned long long steps, unsigned long long chunks,
    unsigned long long reverse) {
  const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= fibers * chunks) return;
  const Fiber from = fiberAt(x, t % fibers, n, inner, reverse != 0);
  Word* const to = y + from.offset;
  const unsigned long long b = t / fibers, start = b * c * w;
  const unsigned long long end = n - start < c * w ? n : start + c * w;
  Word acc = positiveZero();
  if (b != 0) {
    const unsigned long long k = b / steps, part = k * fibers + t % fibers, s = b % steps;
    acc = s == 0 ? candidate(centers[part], chosen[part])
                 : tables[(part * steps + s - 1) * 32 + chosen[part]];
  }
  if (w == 1) {
    unsigned long long p = start;
    constexpr unsigned int wide = 16 / sizeof(Word);
    if (from.step == 1 && (((unsigned long long)from.base | (unsigned long long)to) & 15) == 0 &&
        start % wide == 0) {
      for (; p + 2 * wide <= end; p += 2 * wide) {
        Word v[2 * wide];
        readWide(from.base + p, v);
        readWide(from.base + p + wide, v + wide);
#pragma unroll
        for (unsigned int k = 0; k < 2 * wide; ++k) v[k] = acc = wordPlus(acc, v[k]);
        writeWide(to + p, v);
        writeWide(to + p + wide, v + wide);
      }
    }
    for (; p + 8 <= end; p += 8) {
      Word v[8];
#pragma unroll
      for (unsigned int k = 0; k < 8; ++k) v[k] = from[p + k];
#pragma unroll
      for (unsigned int k = 0; k < 8; ++k) v[k] = acc = wordPlus(acc, v[k]);
#pragma unroll
      for (unsigned int k = 0; k < 8; ++k) to[(long long)(p + k) * from.step] = v[k];
    }
    for (; p < end; ++p) {
      acc = wordPlus(acc, from[p]);
      to[(long long)p * from.step] = acc;
    }
    return;
  }
  for (unsigned long long p = start; p < end; p += w) {
    const unsigned long long stop = end - p < w ? end : p + w;
    Word part = from[p], out = wordPlus(acc, part);
    to[(long long)p * from.step] = out;
    for (unsigned long long q = p + 1; q < stop; ++q) {
      part = wordPlus(part, from[q]);
      out = wordPlus(acc, part);
      to[(long long)q * from.step] = out;
    }
    acc = out;
  }
}
)CUDA";

// The kernel `body`, the one of index `kind`, for `dtype`.
const KernelText& scan_kernel(ScalarType dtype, size_t kind, const char* body) {
  constexpr size_t kinds = 5, dtypes = 32;
  return kernel_text_of<kinds * dtypes>(static_cast<size_t>(dtype) * kinds + kind, [&] {
    return word_source(dtype, std::string(scan_prelude) + scan_tables + body);
  });
}

// The blocks from which a sum is scanned in parts on CUDA; one thread a fiber is as fast below, and
// always on the CPU.
constexpr uint64_t scan_parts_from = 2048;
// The blocks between two values of a table, a multiple of the blocks a group stages.
constexpr uint64_t scan_checkpoint = 128;
// The rounds of tables over every fiber at once before a fiber's block finishes alone. A round after
// a fiber is settled costs two launches that end at once.
constexpr int scan_rounds = 7;

}  // namespace

Tensor scan(const Tensor& x, uint64_t outer, uint64_t n, uint64_t inner, uint64_t width,
            bool reverse) {
  static_assert(thread_lanes == 256);
  const auto dtype = x.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype), "scans: binary32, binary64, binary16 or bfloat16 expected");
  TORCHLEAN_CHECK(width != 0, "scans: a block of at least one position expected");
  TORCHLEAN_CHECK(static_cast<uint64_t>(x.numel()) == outer * n * inner,
                  "scans: the input's size is not the view's");
  const auto input = aten<"contiguous">(x);
  auto out = aten<"empty_like">(input);
  if (input.numel() == 0) return out;
  const auto raw = [](const Tensor& t) { return reinterpret_cast<uint64_t>(t.mutable_data_ptr()); };
  const auto queue = [&](size_t kind, const char* body, uint64_t threads,
                         std::vector<uint64_t> arguments, const std::vector<Tensor>& kept) {
    std::vector<launch> launches{{threads, std::move(arguments)}};
    enqueue_rows(scan_kernel(dtype, kind, body), launches, kept);
  };
  // A width past the axis is one block.
  const uint64_t w = std::min(width, n), fibers = outer * inner, blocks = (n + w - 1) / w;
  const uint64_t back = reverse ? 1 : 0, from = address(input);
  if (blocks < scan_parts_from || x.is_cpu()) {
    queue(4, scan_entries, fibers,
          {from, 0, 0, 0, raw(out), n, inner, fibers, w, blocks, 1, 1, back}, {input, out});
    return out;
  }
  // About `sqrt(blocks) / 2` parts a fiber, so that a part and the walk are of about one length.
  uint64_t parts = 1;
  while (4 * parts * parts < blocks) parts *= 2;
  const uint64_t c = scan_checkpoint, steps = (blocks + parts * c - 1) / (parts * c);
  parts = (blocks + c * steps - 1) / (c * steps);
  const auto fresh = [&](uint64_t count, ScalarType type) {
    return aten<"empty.memory_format">({static_cast<int64_t>(count)}, options(input).dtype(type));
  };
  const auto sums = fresh(fibers * parts, kDouble), centers = fresh(fibers * parts, dtype);
  const auto chosen = fresh(fibers * parts, kInt), settled = fresh(fibers, kInt);
  const auto tables = fresh(fibers * parts * steps * 32, dtype);
  queue(0, scan_estimate, fibers * parts * 32,
        {from, raw(sums), n, inner, fibers, c * steps * w, parts, back}, {input, sums});
  queue(1, scan_guess, fibers * thread_lanes,
        {address(sums), raw(centers), raw(chosen), raw(settled), fibers, parts},
        {sums, centers, chosen, settled});
  for (int round = 0; round < scan_rounds; ++round) {
    queue(2, scan_table, fibers * parts * 8,
          {from, address(centers), address(chosen), raw(tables), n, inner, fibers, w, c, steps, parts,
           back},
          {input, centers, chosen, tables});
    queue(3, scan_resolve, fibers * thread_lanes,
          {from, raw(centers), raw(chosen), raw(tables), n, inner, fibers, w, c, steps, parts, back,
           round + 1 == scan_rounds ? uint64_t{1} : 0, raw(settled)},
          {input, centers, chosen, tables, settled});
  }
  const uint64_t chunks = (blocks + c - 1) / c;
  queue(4, scan_entries, fibers * chunks,
        {from, address(chosen), address(centers), address(tables), raw(out), n, inner, fibers, w, c,
         steps, chunks, back},
        {input, chosen, centers, tables, out});
  return out;
}

}  // namespace torchlean::exact
