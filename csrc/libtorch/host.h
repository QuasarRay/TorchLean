#pragma once

// The CPU as a device of the bridge, beside the GPUs of `gpu.h`: its index, and the compilation,
// loading and launches of generated kernels there (`host.cpp`). A kernel's source is the text the
// GPUs run. The C++ compiler that built the bridge compiles it, with `kernel_header` for the
// device language, into a shared library, and a launch runs its blocks on torch's intra-op threads.
#include <cstdint>
#include <string>
#include <vector>

namespace torchlean __attribute__((visibility("hidden"))) {

// The CPU's device index, `LibTorch.host` in Lean; `-1` is no selection (`controls.cpp`).
inline constexpr std::int32_t host_index = -2;

namespace host {

// What besides its source fixes a kernel's machine code: the compiler, its options, the CPU's
// features and the headers.
const std::string& identity();
// The shared library of the kernel `source`. A failed compilation throws, with the compiler's log.
std::string compile(const std::string& source);

// A loaded kernel, which its destruction unloads.
class Library {
 public:
  explicit Library(const std::string& image);
  ~Library();
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  // Runs the kernel's `count` threads in blocks of `lanes` on `words`, its arguments, and returns
  // when all have run. A kernel that reads its indices only as the number of its thread in the
  // launch runs in smaller blocks where few threads would leave CPU threads idle.
  void launch(std::uint64_t count, unsigned lanes, const std::vector<std::uint64_t>& words) const;

 private:
  void* handle_;
  bool any_width_;
  void (*run_)(const std::uint64_t* words, unsigned first, unsigned last, unsigned lanes,
               char* stacks);
};

// The most threads of a block, and the bytes of the stack each has where a block's threads wait
// for one another.
inline constexpr unsigned lane_limit = 1024;
inline constexpr std::size_t stack_bytes = std::size_t{64} << 10;

// The device language on the CPU, before every kernel. Arithmetic is the CPU's IEEE arithmetic,
// rounded to nearest even as the GPU's `_rn` functions round; a directed function gives a bound
// one step outside the nearest result, so an interval still holds the exact value. A kernel gets
// its indices as parameters (`compile` adds them), so a loop over a block's threads vectorizes.
// The threads of a block that wait for one another (TL_FIBERS) are fibers of one CPU thread in
// turn: each runs to its next wait, and one that has returned waits for the block's end. In the
// loop of the others a wait does not compile.
inline constexpr char kernel_header[] = R"CPP(
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <utility>
#if defined(TL_FIBERS) && !defined(__x86_64__)
#include <ucontext.h>
#endif
struct uint3 { unsigned int x, y, z; };
struct uint4 { unsigned int x, y, z, w; };
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) {
  return {x, y, z, w};
}
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __global__ inline __attribute__((always_inline))
#define __shared__ static __thread
#define __launch_bounds__(...)
template <typename To, typename From> inline To tl_bits(From x) {
  static_assert(sizeof(To) == sizeof(From));
  To y;
  memcpy(&y, &x, sizeof y);
  return y;
}
inline float __uint_as_float(unsigned int x) { return tl_bits<float>(x); }
inline float __int_as_float(int x) { return tl_bits<float>(x); }
inline unsigned int __float_as_uint(float x) { return tl_bits<unsigned int>(x); }
inline int __float_as_int(float x) { return tl_bits<int>(x); }
inline double __longlong_as_double(long long x) { return tl_bits<double>(x); }
inline long long __double_as_longlong(double x) { return tl_bits<long long>(x); }
inline float __double2float_rn(double x) { return (float)x; }
inline float __fadd_rn(float x, float y) { return x + y; }
inline float __fsub_rn(float x, float y) { return x - y; }
inline float __fmul_rn(float x, float y) { return x * y; }
inline float __fdiv_rn(float x, float y) { return x / y; }
inline float __fsqrt_rn(float x) { return sqrtf(x); }
// GCC turns the negation of a fused multiply-add into the fused operation on negated operands,
// which changes the sign of an exact zero. A zero word that it cannot assume keeps them apart.
extern "C" {
__attribute__((visibility("default"))) unsigned int tl_zero32 = 0;
__attribute__((visibility("default"))) unsigned long long tl_zero64 = 0;
}
inline float __fmaf_rn(float x, float y, float z) {
  return tl_bits<float>(tl_bits<unsigned int>(fmaf(x, y, z)) ^ tl_zero32);
}
inline double __dadd_rn(double x, double y) { return x + y; }
inline double __dsub_rn(double x, double y) { return x - y; }
inline double __dmul_rn(double x, double y) { return x * y; }
inline double __ddiv_rn(double x, double y) { return x / y; }
inline double __dsqrt_rn(double x) { return sqrt(x); }
inline double __fma_rn(double x, double y, double z) {
  return tl_bits<double>(tl_bits<unsigned long long>(fma(x, y, z)) ^ tl_zero64);
}
#define TL_DIRECTED(NAME, OP) \
  inline double NAME##_ru(double x, double y) { return nextafter(x OP y, INFINITY); } \
  inline double NAME##_rd(double x, double y) { return nextafter(x OP y, -INFINITY); }
TL_DIRECTED(__dadd, +)
TL_DIRECTED(__dsub, -)
TL_DIRECTED(__dmul, *)
TL_DIRECTED(__ddiv, /)
inline int __clz(unsigned int x) { return x ? __builtin_clz(x) : 32; }
inline unsigned long long __umul64hi(unsigned long long x, unsigned long long y) {
  return (unsigned long long)(((unsigned __int128)x * y) >> 64);
}
inline unsigned long long __brevll(unsigned long long x) {
  x = __builtin_bswap64(x);
  x = (x >> 4 & 0x0f0f0f0f0f0f0f0fULL) | (x & 0x0f0f0f0f0f0f0f0fULL) << 4;
  x = (x >> 2 & 0x3333333333333333ULL) | (x & 0x3333333333333333ULL) << 2;
  return (x >> 1 & 0x5555555555555555ULL) | (x & 0x5555555555555555ULL) << 1;
}
template <typename T> inline T atomicCAS(T* at, T expected, T desired) {
  __atomic_compare_exchange_n(at, &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return expected;
}
template <typename T> inline T atomicMax(T* at, T x) {
  T held = __atomic_load_n(at, __ATOMIC_RELAXED);
  while (held < x && !__atomic_compare_exchange_n(at, &held, x, false, __ATOMIC_SEQ_CST,
                                                  __ATOMIC_RELAXED)) {}
  return held;
}
#ifdef TL_FIBERS
static __thread uint3 threadIdx, blockDim;
struct tl_fibers {
#ifdef __x86_64__
  void* at[1025];
#else
  ucontext_t at[1025];
#endif
  const uint64_t* words;
  unsigned first, last, finished, epoch;
  unsigned char phase[1024];
  int any[3];
  unsigned long long exchanged[2][1024];
};
static __thread tl_fibers* tl;
static void tl_blocks();
#ifdef __x86_64__
// Saves the callee-saved registers on this stack and its pointer in `*from`, and goes on at `to`.
extern "C" void tl_go(void** from, void* to);
asm(".text\n.type tl_go,@function\ntl_go:\n"
    "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
    "movq %rsp,(%rdi)\nmovq %rsi,%rsp\n"
    "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");
static void tl_switch(unsigned from, unsigned to) { tl_go(&tl->at[from], tl->at[to]); }
static void tl_start(unsigned fiber, char* stack, size_t bytes) {
  void** top = (void**)(stack + bytes) - 2;
  *top = (void*)&tl_blocks;
  tl->at[fiber] = top - 6;
}
#else
static void tl_switch(unsigned from, unsigned to) { swapcontext(&tl->at[from], &tl->at[to]); }
static void tl_start(unsigned fiber, char* stack, size_t bytes) {
  getcontext(&tl->at[fiber]);
  tl->at[fiber].uc_stack.ss_sp = stack;
  tl->at[fiber].uc_stack.ss_size = bytes;
  makecontext(&tl->at[fiber], tl_blocks, 0);
}
#endif
static void __syncthreads() {
  const unsigned from = threadIdx.x, to = from + 1 < blockDim.x ? from + 1 : 0;
  if (to == from) return;
  threadIdx.x = to;
  tl_switch(from, to);
}
// Whether `x` holds on a thread of the block. A thread's calls take the three places in turn, and
// each clears the next, which every thread has read by then.
static int __syncthreads_or(int x) {
  const unsigned at = threadIdx.x, p = tl->phase[at];
  tl->phase[at] = (p + 1) % 3;
  if (x) tl->any[p] = 1;
  tl->any[(p + 1) % 3] = 0;
  __syncthreads();
  return tl->any[p];
}
template <typename T> static T __shfl_xor_sync(unsigned, T x, unsigned offset) {
  const unsigned at = threadIdx.x, p = tl->phase[at] & 1;
  tl->phase[at] = p ^ 1;
  memcpy(&tl->exchanged[p][at], &x, sizeof x);
  __syncthreads();
  memcpy(&x, &tl->exchanged[p][at ^ offset], sizeof x);
  return x;
}
#else
#define TL_WAITS __attribute__((error("a thread waits")))
TL_WAITS void __syncthreads();
TL_WAITS int __syncthreads_or(int);
template <typename T> TL_WAITS T __shfl_xor_sync(unsigned, T, unsigned);
#endif
)CPP";

// After every kernel: its launch over a range of blocks, and whether it runs under any width.
inline constexpr char kernel_footer[] = R"CPP(
#ifndef TL_ANY_WIDTH
#define TL_ANY_WIDTH 0
#endif
extern "C" __attribute__((visibility("default"))) const bool torchlean_any_width = TL_ANY_WIDTH;
template <auto Kernel> struct tl_launch;
template <typename... A, void (*Kernel)(uint3, uint3, uint3, A...)> struct tl_launch<Kernel> {
  template <typename T> static T argument(uint64_t word) {
    T x;
    memcpy(&x, &word, sizeof x);
    return x;
  }
  template <size_t... I>
  static __forceinline__ void lane(unsigned block, unsigned at, unsigned lanes,
                                   const uint64_t* words, std::index_sequence<I...>) {
    Kernel({block, 0, 0}, {at, 0, 0}, {lanes, 1, 1}, argument<A>(words[I])...);
  }
  static void blocks(const uint64_t* words, unsigned first, unsigned last, unsigned lanes) {
    for (unsigned block = first; block < last; ++block)
#pragma omp simd
      for (unsigned at = 0; at < lanes; ++at)
        lane(block, at, lanes, words, std::index_sequence_for<A...>());
  }
#ifdef TL_FIBERS
  static void fiber() {
    for (unsigned block = tl->first; ; ++block) {
      lane(block, threadIdx.x, blockDim.x, tl->words, std::index_sequence_for<A...>());
      const unsigned epoch = tl->epoch;
      if (++tl->finished == blockDim.x) {
        tl->finished = 0;
        ++tl->epoch;
        if (block + 1 == tl->last) tl_switch(threadIdx.x, 1024);
      }
      while (tl->epoch == epoch) __syncthreads();
    }
  }
#endif
};
#ifdef TL_FIBERS
static void tl_blocks() { tl_launch<&torchlean_kernel>::fiber(); }
#endif
extern "C" __attribute__((visibility("default"))) void torchlean_launch(
    const uint64_t* words, unsigned first, unsigned last, unsigned lanes, char* stacks) {
#ifdef TL_FIBERS
  static __thread tl_fibers fibers;
  tl = &fibers;
  fibers.words = words;
  fibers.first = first;
  fibers.last = last;
  fibers.finished = 0;
  memset(fibers.phase, 0, sizeof fibers.phase);
  memset(fibers.any, 0, sizeof fibers.any);
  for (unsigned at = 0; at < lanes; ++at)
    tl_start(at, stacks + at * TL_STACK_BYTES, TL_STACK_BYTES);
  threadIdx = {0, 0, 0};
  blockDim = {lanes, 1, 1};
  tl_switch(1024, 0);
#else
  tl_launch<&torchlean_kernel>::blocks(words, first, last, lanes);
#endif
}
)CPP";

}  // namespace host
}  // namespace torchlean
