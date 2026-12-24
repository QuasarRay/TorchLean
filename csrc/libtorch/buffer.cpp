// Buffers: the Lean handles and their ownership counters, dtypes, transfers between the host and
// the device, constructors and copies.
#include "torchlean_libtorch.h"
#include "replay.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <memory>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace torchlean {

// An uninitialized vector of `size` entries of `dtype` in host memory, pinned for a GPU's copies.
Tensor pinned_host(int64_t size, ScalarType dtype) {
  if (device_index() == host_index)
    return aten<"empty.memory_format">({size}, tensor_options{dtype, Device(kCPU)});
  const int64_t stride = 1;
  AtenTensorHandle handle = nullptr;
  check(aoti_torch_empty_strided_pinned(1, &size, &stride, code(dtype),
                                        aoti_torch_device_type_cpu(), 0, &handle));
  return Tensor(handle);
}

}  // namespace torchlean

namespace {

using namespace torchlean;

struct Counter {
  std::atomic<uint64_t> live{0}, peak{0}, created{0}, retired{0};

  void add(uint64_t amount) {
    created.fetch_add(1, std::memory_order_relaxed);
    const uint64_t next = live.fetch_add(amount, std::memory_order_relaxed) + amount;
    uint64_t previous = peak.load(std::memory_order_relaxed);
    while (previous < next &&
           !peak.compare_exchange_weak(previous, next, std::memory_order_relaxed)) {}
  }

  void remove(uint64_t amount) {
    retired.fetch_add(1, std::memory_order_relaxed);
    live.fetch_sub(amount, std::memory_order_relaxed);
  }
};

// Logical ownership counters charge every nonempty boxed buffer its logical bytes, so storage that
// several buffers share counts once for each; ATen temporaries are not counted.
// The separate upstream allocator counters include storage allocated inside ATen kernels.
Counter payloads;
Counter wrappers;

// The bytes of `x`'s elements.
size_t nbytes(const Tensor& x) {
  return static_cast<size_t>(x.numel()) * static_cast<size_t>(x.element_size());
}

// Drop the handle's storage ownership; `release_data` also notifies a replay region holding it
// (`replay::forget`).
bool drop_data(torchlean_cuda_buffer* buffer) {
  if (!buffer || !buffer->tensor) return false;
  const size_t size = buffer->size;
  const size_t bytes = nbytes(*buffer->tensor);
  buffer->tensor.reset();
  buffer->size = 0;
  if (size != 0) payloads.remove(bytes);
  return size != 0;
}

bool release_data(torchlean_cuda_buffer* buffer) {
  if (!buffer) return false;
  if (buffer->replay_epoch.load(std::memory_order_relaxed)) torchlean::replay::forget(buffer);
  return drop_data(buffer);
}

void finalize(void* pointer) {
  auto* buffer = static_cast<torchlean_cuda_buffer*>(pointer);
  if (!buffer) return;
  release_data(buffer);
  if (buffer->format) lean_dec(buffer->format);
  delete buffer;
  wrappers.remove(1);
}

void foreach_reference(void* pointer, b_lean_obj_arg visitor) {
  auto* buffer = static_cast<torchlean_cuda_buffer*>(pointer);
  if (buffer && buffer->format) {
    lean_inc(visitor);
    lean_inc(buffer->format);
    lean_dec(lean_apply_1(visitor, buffer->format));
  }
}

lean_external_class* buffer_class() {
  static lean_external_class* result =
      lean_register_external_class(finalize, foreach_reference);
  return result;
}

int64_t signed_bits(uint64_t value) {
  int64_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

Tensor shift_right(const Tensor& value, int64_t amount) {
  // ATen int64 shifts are arithmetic; masking recovers the unsigned SplitMix shift.
  const auto mask = static_cast<int64_t>(UINT64_MAX >> amount);
  return aten<"bitwise_and.Tensor">(
      aten<"bitwise_right_shift.Tensor">(value, scalar_for(value, amount)),
      scalar_for(value, mask));
}

// `key` is one Long entry on the device: the draws of other keys run the same kernels.
Tensor splitmix_draws(uint32_t n, const Tensor& key) {
  const auto counter = arange(static_cast<int64_t>(n), torchlean::options().dtype(kLong));
  auto value =
      add(counter, add(key, scalar_for(key, signed_bits(UINT64_C(0x9e3779b97f4a7c15)))));
  value = aten<"mul.Tensor">(aten<"bitwise_xor.Tensor">(value, shift_right(value, 30)),
                             scalar_for(value, signed_bits(UINT64_C(0xbf58476d1ce4e5b9))));
  value = aten<"mul.Tensor">(aten<"bitwise_xor.Tensor">(value, shift_right(value, 27)),
                             scalar_for(value, signed_bits(UINT64_C(0x94d049bb133111eb))));
  return aten<"bitwise_and.Tensor">(aten<"bitwise_xor.Tensor">(value, shift_right(value, 31)),
                                    scalar_for(value, INT64_C(0xffffffff)));
}

// Draws on the grid `u / 2^32`, each rounded once to `dtype`.
Tensor uniform(uint32_t n, const Tensor& key, ScalarType dtype) {
  const auto draws = aten<"to.dtype">(splitmix_draws(n, key), kDouble);
  return narrowed(aten<"div.Tensor">(draws, scalar_for(draws, 4294967296.0)), dtype);
}

// The keep mask of `Random.keepBit`: one where the draw `u / 2^32` is below `p` rounded to `dtype`.
// Both are compared in binary64, where both are exact (`u` has 32 bits and `p` is a value of a
// narrower format), so the mask keeps exactly the draws `u < ceil(2^32 p)`.
Tensor bernoulli(uint32_t n, double probability, const Tensor& key, ScalarType dtype) {
  const double p = rounded(probability, dtype);
  if (!(p > 0.0)) return aten<"zeros">({n}, torchlean::options().dtype(dtype));
  if (!(1.0 > p)) return aten<"ones">({n}, torchlean::options().dtype(dtype));
  const auto draws = uniform(n, key, kDouble);
  return aten<"to.dtype">(aten<"lt.Tensor">(draws, scalar_for(draws, p)), dtype);
}

// The device tensor of the `n` entries of the host array `object` of `kind` (a `FloatArray`, an
// `Array` of naturals or a `Float32Array`, which `stage` reads) in `dtype`. The
// values are copied into pinned memory before Lean can release or mutate the borrowed host array.
// The transfer from there does not block the host: ATen's caching host allocator keeps the pinned
// block until the copy has run on the current stream. On the CPU the staged values are the tensor.
// A replay being captured copies from its own pinned buffer, which each replay fills.
Tensor upload_entries(b_lean_obj_arg object, ScalarType dtype, size_t n,
                      torchlean::HostKind kind) {
  TORCHLEAN_CHECK(n <= INT64_MAX, "LibTorch upload: input is too large");
  if (n == 0) return aten<"empty.memory_format">({0}, torchlean::options().dtype(dtype));
  const auto size = static_cast<int64_t>(n);
  if (auto* staging = torchlean::replay::staging(object, dtype, n, kind)) {
    auto out = aten<"empty.memory_format">({size}, torchlean::options().dtype(dtype));
    copy_from_host(out, staging->const_data_ptr());
    return out;
  }
  auto pinned = pinned_host(size, dtype);
  torchlean::stage(object, dtype, pinned, kind);
  torchlean::profiler::counts.upload_bytes += torchlean::byte_size(pinned);
  if (torchlean::device_index() == host_index) return pinned;
  return aten<"to.dtype_layout">(pinned, tensor_options{}.device(torchlean::device()), true, true);
}

Tensor upload(b_lean_obj_arg object, ScalarType dtype) {
  return upload_entries(object, dtype, lean_sarray_size(object), torchlean::HostKind::floats);
}

// The device tensor of the `Float32Array` `object` in `dtype` (`Buffer.ofBinary32ArrayIO`):
// `upload` of the array's values widened to binary64, without that intermediate array.
Tensor upload_binary32(b_lean_obj_arg object, ScalarType dtype) {
  TORCHLEAN_CHECK(torchlean::is_binary32_array(object),
                  "LibTorch upload: expected a Float32Array");
  return upload_entries(object, dtype, torchlean::host_count(object, torchlean::HostKind::binary32),
                        torchlean::HostKind::binary32);
}

// The device cache: device tensors of host arrays that a program uploads again and again, each
// entry the upload of one host array (a `FloatArray`, a Lean `Array` of naturals or Booleans, or a
// `Float32Array`, `HostKind`) in one dtype on one device. The entry holds a
// reference to the array, so the array is not freed or reused while the entry lives, and Lean does
// not change an array that has more than one reference: an array with the same address therefore
// has the same entries (identity). Two kinds of call use it.
//
// Constants and masks (`Buffer.ofConstantIO`, `Buffer.ofMask`, `cached_naturals`): data that never
// changes, such as a constant's values, an attention mask or a select condition. Another array of
// equal entries (content: a hash of the entries, then a comparison) finds the entry too.
//
// Resident uploads (`Buffer.ofFloatArrayIO` and `Buffer.ofBinary32ArrayIO` with `resident`): data
// that one host array holds at every step, such as a bound sample. They look entries up by identity
// alone, since hashing and comparing an input costs about as much as staging it again. A resident
// entry whose array only the cache still holds can never be found again, and goes at the next
// insertion. A resident upload is not part of a replay region (`replay.h`): it returns the cached
// tensor, which the region reads as an outside buffer, copied on the device into the replay's copy
// before each replay; only an array the cache does not hold is staged and uploaded, before the
// replay launches the graph that reads it.
//
// A hit returns a new handle on the cached tensor, which no native operation writes (the backend's
// rule, `share`). The table is one for the process. An insertion drops the resident entries whose
// array is gone, then the least recently used entries beyond `kEntries` or beyond the byte budget
// (`budget`, `LibTorch.DeviceCache.setBudget`), except that the entry just inserted always stays. A
// resident upload larger than the budget is not cached: it is the plain upload, replayable as any.
// Each thread finds the entries it has used in a front of its own, which it reads without a lock
// and which does not keep an entry the table has dropped; the table's lock is held only to look
// entries up and to insert them, never while an array is hashed or compared or a tensor uploaded,
// so two threads that miss the same array at once may each upload it, and the first insertion
// wins. Inside a replay region constants and masks do not use the cache: the call is a plain staged
// upload, which each replay fills from its own array, so a replay never reads a cached tensor it did
// not record.
namespace device_cache {

constexpr size_t kEntries = 512;

// The byte budget of the entries, which also bounds a dataset a session keeps on the device
// (`Session.bind`).
std::atomic<size_t> budget{size_t{1} << 30};

// The clock of the entries' last use.
uint64_t clock_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

struct Entry {
  lean_object* object;
  ScalarType dtype;
  std::int32_t device;
  HostKind kind;
  // Whether a lookup by content finds it (a constant's or a mask's entry), with `hash` the hash of
  // its entries; a resident entry is found by identity only.
  bool content;
  uint64_t hash;
  // For a value derived from `object` and another array (`resident_derived`), that array, with
  // `hash` the hash of its entries; null for an upload.
  lean_object* with;
  size_t bytes;
  Tensor tensor;
  // When a lookup last found it.
  mutable std::atomic<uint64_t> used;
  Entry(lean_object* array, ScalarType type, std::int32_t index, HostKind host, bool by_content,
        uint64_t fingerprint, Tensor value, lean_object* other = nullptr)
      : object(array), dtype(type), device(index), kind(host), content(by_content),
        hash(fingerprint), with(other), bytes(torchlean::byte_size(value)),
        tensor(std::move(value)), used(clock_ns()) {
    lean_mark_mt(object);
    lean_inc(object);
    if (with) {
      lean_mark_mt(with);
      lean_inc(with);
    }
  }
  Entry(const Entry&) = delete;
  Entry& operator=(const Entry&) = delete;
  ~Entry() {
    lean_dec(object);
    if (with) lean_dec(with);
  }
  // A resident entry whose array only the cache holds, in `held` of its entries: no caller can give
  // that array again. The array was marked for threads when the entry was made, so its count of
  // references is negated.
  bool gone(int held) const {
    return !content && __atomic_load_n(&object->m_rc, __ATOMIC_ACQUIRE) >= -held;
  }
};
using Held = std::shared_ptr<const Entry>;

// An entry's identity (`word` the array's address, `with` the hash of the other array a derived value
// depends on and zero for an upload) or content (`word` the hash of its entries), in a dtype on a
// device.
struct Key {
  uint64_t word;
  ScalarType dtype;
  std::int32_t device;
  uint64_t with = 0;
  bool operator==(const Key&) const = default;
};
struct KeyHash {
  size_t operator()(const Key& key) const {
    uint64_t h = (key.word ^ key.with) * 0x9e3779b97f4a7c15ULL;
    h ^= (static_cast<uint64_t>(static_cast<int>(key.dtype)) << 40) ^
         static_cast<uint64_t>(static_cast<uint32_t>(key.device));
    return static_cast<size_t>(h ^ (h >> 29));
  }
};

Key identity_of(const lean_object* object, ScalarType dtype, std::int32_t device) {
  return {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(object)), dtype, device};
}

Key identity_of(const Entry& entry) {
  auto key = identity_of(entry.object, entry.dtype, entry.device);
  if (entry.with) key.with = entry.hash | 1;
  return key;
}

Key content_of(const Entry& entry) { return {entry.hash, entry.dtype, entry.device}; }

struct Table {
  std::mutex mutex;
  std::unordered_map<Key, Held, KeyHash> by_object;
  std::unordered_multimap<Key, Held, KeyHash> by_content;
  size_t bytes = 0;
};

Table& table() {
  static Table* instance = new Table;  // never destroyed: entries outlive static destruction
  return *instance;
}

// The entries this thread has found: by identity, for an entry found by its own array, and by
// content, for every constant's or mask's. It holds them weakly, so an entry the table drops goes
// when its last lookup ends, and a lookup that meets an entry gone erases it. It keeps at most twice
// `kEntries` of them, those gone dropped first.
struct Front {
  std::unordered_map<Key, std::weak_ptr<const Entry>, KeyHash> by_object;
  std::unordered_multimap<Key, std::weak_ptr<const Entry>, KeyHash> by_content;
};
thread_local Front front;

void remember(const Held& entry, const lean_object* object) {
  if (front.by_object.size() + front.by_content.size() >= 2 * kEntries) {
    std::erase_if(front.by_object, [](const auto& item) { return item.second.expired(); });
    std::erase_if(front.by_content, [](const auto& item) { return item.second.expired(); });
    if (front.by_object.size() + front.by_content.size() >= 2 * kEntries) {
      front.by_object.clear();
      front.by_content.clear();
    }
  }
  if (entry->content) front.by_content.emplace(content_of(*entry), entry);
  if (entry->object == object)
    front.by_object[identity_of(*entry)] = entry;
}

// The bytes of a host array's entries: the values of a `FloatArray` or a `Float32Array`, the boxed
// words of an `Array` of Booleans or small naturals.
std::pair<const void*, size_t> contents(b_lean_obj_arg object) {
  if (lean_is_array(const_cast<lean_object*>(object)))
    return {lean_array_cptr(const_cast<lean_object*>(object)),
            lean_array_size(object) * sizeof(lean_object*)};
  return {lean_sarray_cptr(const_cast<lean_object*>(object)),
          lean_sarray_size(object) * lean_sarray_elem_size(object)};
}

uint64_t fingerprint(b_lean_obj_arg object) {
  const auto [data, n] = contents(object);
  const uint64_t h =
      std::hash<std::string_view>()(std::string_view(static_cast<const char*>(data), n));
  return (h ^ n) * 2 + (lean_is_array(const_cast<lean_object*>(object)) ? 1 : 0);
}

bool equal(b_lean_obj_arg a, b_lean_obj_arg b) {
  if (lean_is_array(const_cast<lean_object*>(a)) != lean_is_array(const_cast<lean_object*>(b)))
    return false;
  const auto [x, m] = contents(a);
  const auto [y, n] = contents(b);
  return m == n && std::memcmp(x, y, n) == 0;
}

Tensor upload_kind(b_lean_obj_arg object, ScalarType dtype, HostKind kind) {
  switch (kind) {
    case HostKind::floats: return upload(object, dtype);
    case HostKind::naturals: return upload_naturals(object, dtype);
    case HostKind::binary32: return upload_binary32(object, dtype);
  }
  torchlean::fail("LibTorch upload: unknown host array");
}

Tensor use(const Held& entry) {
  entry->used.store(clock_ns(), std::memory_order_relaxed);
  return entry->tensor;
}

// Drop `gone` from the table's two indexes, its bytes from the count, and keep it in `dropped`, which
// releases it after the lock.
void forget(Table& t, const Held& gone, std::vector<Held>& dropped) {
  if (const auto it = t.by_object.find(identity_of(*gone));
      it != t.by_object.end() && it->second == gone)
    t.by_object.erase(it);
  if (gone->content)
    for (auto [it, end] = t.by_content.equal_range(content_of(*gone)); it != end; ++it)
      if (it->second == gone) {
        t.by_content.erase(it);
        break;
      }
  t.bytes -= gone->bytes;
  dropped.push_back(gone);
}

// With the table's lock held: drop the resident entries whose array is gone, then the least
// recently used entries but `keep` while more than `kEntries` remain or their bytes exceed the
// budget.
void trim(Table& t, const Held& keep, std::vector<Held>& dropped) {
  std::vector<Held> gone;
  // The entries of each array: an upload's and those derived from it.
  std::unordered_map<const lean_object*, int> held;
  for (const auto& [key, entry] : t.by_object) ++held[entry->object];
  for (const auto& [key, entry] : t.by_object)
    if (entry != keep && entry->gone(held[entry->object])) gone.push_back(entry);
  for (const auto& entry : gone) forget(t, entry, dropped);
  const size_t limit = budget.load(std::memory_order_relaxed);
  while (t.by_object.size() > kEntries || (t.bytes > limit && t.by_object.size() > (keep ? 1 : 0))) {
    Held oldest;
    for (const auto& [key, entry] : t.by_object)
      if (entry != keep && (!oldest || entry->used.load(std::memory_order_relaxed) <
                                           oldest->used.load(std::memory_order_relaxed)))
        oldest = entry;
    if (!oldest) break;
    forget(t, oldest, dropped);
  }
}

// Insert `entry` under its identity unless another thread inserted the same array meanwhile, and
// return the entry kept. Dropped entries are released after the lock, as is `entry` when another
// thread's is kept.
Held insert(Held entry) {
  Table& t = table();
  std::vector<Held> dropped;
  std::lock_guard<std::mutex> lock(t.mutex);
  const Key identity = identity_of(*entry);
  if (const auto it = t.by_object.find(identity); it != t.by_object.end()) {
    dropped.push_back(std::move(entry));
    return it->second;
  }
  t.by_object.emplace(identity, entry);
  if (entry->content) t.by_content.emplace(content_of(*entry), entry);
  t.bytes += entry->bytes;
  trim(t, entry, dropped);
  return entry;
}

// The entry of `object` in this thread's front, then in the table.
Held find(b_lean_obj_arg object, const Key& identity) {
  if (const auto it = front.by_object.find(identity); it != front.by_object.end()) {
    if (auto entry = it->second.lock()) return entry;
    front.by_object.erase(it);
  }
  Table& t = table();
  std::lock_guard<std::mutex> lock(t.mutex);
  if (const auto it = t.by_object.find(identity); it != t.by_object.end()) return it->second;
  return nullptr;
}

// A constant's or a mask's device tensor: the entry of the same array, or of an array of the same
// entries, or a new entry.
Tensor constant(b_lean_obj_arg object, ScalarType dtype, HostKind kind) {
  if (torchlean::replay::region) return upload_kind(object, dtype, kind);
  const std::int32_t device = torchlean::device_index();
  const Key identity = identity_of(object, dtype, device);
  if (const auto entry = find(object, identity)) {
    remember(entry, object);
    return use(entry);
  }
  const uint64_t hash = fingerprint(object);
  const Key content{hash, dtype, device};
  for (auto [it, end] = front.by_content.equal_range(content); it != end;) {
    if (const auto entry = it->second.lock()) {
      if (entry->kind == kind && equal(entry->object, object)) return use(entry);
      ++it;
    } else {
      it = front.by_content.erase(it);
    }
  }
  std::vector<Held> candidates;
  {
    Table& t = table();
    std::lock_guard<std::mutex> lock(t.mutex);
    for (auto [it, end] = t.by_content.equal_range(content); it != end; ++it)
      candidates.push_back(it->second);
  }
  for (const auto& candidate : candidates)
    if (candidate->kind == kind && equal(candidate->object, object)) {
      remember(candidate, object);
      return use(candidate);
    }
  const auto entry =
      insert(std::make_shared<const Entry>(const_cast<lean_object*>(object), dtype, device, kind,
                                           true, hash, upload_kind(object, dtype, kind)));
  remember(entry, object);
  return use(entry);
}

// Whether the resident upload of `object` of `kind` into the dtype of Lean's code `dtype` fits the
// budget; false for a code that is no native dtype, whose plain upload reports it.
bool fits(b_lean_obj_arg object, uint8_t dtype, HostKind kind) {
  const size_t width = dtype == 0 ? 4 : dtype == 1 ? 8 : dtype == 3 || dtype == 4 ? 2 : 0;
  return width != 0 && torchlean::host_count(object, kind) <= budget.load(std::memory_order_relaxed) / width;
}

// A resident upload's device tensor: the entry of the same array, or a new entry.
Tensor resident(b_lean_obj_arg object, ScalarType dtype, HostKind kind) {
  const Key identity = identity_of(object, dtype, torchlean::device_index());
  auto entry = find(object, identity);
  if (!entry)
    entry = insert(std::make_shared<const Entry>(const_cast<lean_object*>(object), dtype,
                                                 identity.device, kind, false, 0,
                                                 upload_kind(object, dtype, kind)));
  remember(entry, object);
  return use(entry);
}

// The value `make` computes from `object` and `with`: the entry of the same array and an array of
// the entries of `with`, or a new entry; the value itself, not kept, beside an entry whose `with` has
// the same hash and other entries.
Tensor derived(b_lean_obj_arg object, b_lean_obj_arg with, const std::function<Tensor()>& make) {
  const uint64_t hash = fingerprint(with);
  Key identity = identity_of(object, kDouble, torchlean::device_index());
  identity.with = hash | 1;
  auto entry = find(object, identity);
  if (entry && !equal(entry->with, with)) return make();
  if (!entry)
    entry = insert(std::make_shared<const Entry>(const_cast<lean_object*>(object), kDouble,
                                                 identity.device, HostKind::naturals, false, hash,
                                                 make(), const_cast<lean_object*>(with)));
  remember(entry, object);
  return use(entry);
}

// The entries of the table and their device bytes.
std::pair<size_t, size_t> size() {
  Table& t = table();
  std::lock_guard<std::mutex> lock(t.mutex);
  return {t.by_object.size(), t.bytes};
}

// Set the budget and drop the entries beyond it at once.
void set_budget(size_t bytes) {
  budget.store(bytes, std::memory_order_relaxed);
  Table& t = table();
  std::vector<Held> dropped;
  std::lock_guard<std::mutex> lock(t.mutex);
  trim(t, nullptr, dropped);
}

}  // namespace device_cache

}  // namespace

namespace torchlean {
Tensor cached_naturals(b_lean_obj_arg object, ScalarType dtype) {
  return device_cache::constant(object, dtype, HostKind::naturals);
}

Tensor resident_naturals(b_lean_obj_arg object) {
  return device_cache::resident(object, kDouble, HostKind::naturals);
}

Tensor resident_derived(b_lean_obj_arg object, b_lean_obj_arg with,
                        const std::function<Tensor()>& make) {
  return device_cache::derived(object, with, make);
}
}  // namespace torchlean

namespace {

// The halves `[high, low]` of a draw's key, from a `FloatArray`, as two Long entries on the device.
// They go through `upload`, so a replay copies each call's key in, as it does an upload's values,
// and compares only that there are two.
Tensor key_halves(b_lean_obj_arg halves) {
  TORCHLEAN_CHECK(lean_sarray_size(halves) == 2, "LibTorch random draw: a key has two halves");
  return upload(halves, kLong);
}

// A draw's key on the device, one Long entry `high * 2^32 + low` (modulo 2^64), from its halves
// (`key_halves`).
Tensor device_key(const Tensor& words) {
  return add(aten<"mul.Tensor">(aten<"narrow">(words, 0, 0, 1),
                                scalar_for(words, INT64_C(1) << 32)),
             aten<"narrow">(words, 0, 1, 1));
}

// `uniform`'s draws (no `p`) or `bernoulli`'s mask at `p` in binary32 or binary64, as one generated
// kernel over the key's halves (`key_halves`): thread `k` forms the key and `splitmix_draws`'s word
// `k` in unsigned 64-bit arithmetic, whose wrapping sums and products and logical shifts have the
// bits of the ATen ops' int64 ones (`shift_right` masks the arithmetic shift to the logical one),
// and divides the word by 2^32 in binary64, exactly. A draw rounds that once to the dtype with a C
// cast (to nearest, ties to even, as `narrowed`'s `to.dtype` rounds). A mask compares the exact
// binary64 fraction with `p`, rounded to the dtype already and held in binary64, as `bernoulli`'s
// `lt` does. The ATen ops launch about twenty kernels a draw; this launches one. `p` must lie
// strictly between 0 and 1 (`bernoulli` handles the ends).
Tensor fused_draws(uint32_t n, const Tensor& words, ScalarType dtype, std::optional<double> p) {
  const bool single = dtype == kFloat;
  TORCHLEAN_CHECK(single || dtype == kDouble, "LibTorch random draw: the fused draw is binary32 "
                  "or binary64");
  auto out = aten<"empty.memory_format">({static_cast<int64_t>(n)},
                                         torchlean::options().dtype(dtype));
  if (n == 0) return out;
  const std::string type = single ? "float" : "double";
  const auto& source = kernel_text_of<4>((single ? 0 : 1) + (p ? 2 : 0), [&]() -> std::string {
    return "extern \"C\" __global__ void torchlean_kernel(const long long* halves, " + type +
      "* out, unsigned long long p, unsigned long long n) {\n"
      "  unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (k >= n) return;\n"
      "  unsigned long long key = (unsigned long long)halves[0] * 4294967296ULL +\n"
      "    (unsigned long long)halves[1];\n"
      "  unsigned long long z = k + (key + 0x9e3779b97f4a7c15ULL);\n"
      "  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;\n"
      "  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;\n"
      "  z = (z ^ (z >> 31)) & 0xffffffffULL;\n"
      "  double u = (double)z / 4294967296.0;\n" +
      (p ? "  out[k] = u < __longlong_as_double((long long)p) ? (" + type + ")1 : (" + type +
               ")0;\n"
         : "  out[k] = (" + type + ")u;\n") +
      "}\n";
  });
  uint64_t threshold = 0;
  if (p) std::memcpy(&threshold, &*p, sizeof threshold);
  std::vector<launch> launches{{n, {reinterpret_cast<uint64_t>(words.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(out.mutable_data_ptr()),
                                    threshold, static_cast<uint64_t>(n)}}};
  enqueue_rows(source, launches, {words, out});
  return out;
}

bool fused_draw_dtype(ScalarType dtype) { return dtype == kFloat || dtype == kDouble; }

// A binary32 or binary64 buffer comes to the host in its own dtype and widens to binary64 in a
// plain loop on the calling thread, exactly, as `stage` narrows: an ATen host conversion of more
// than a few thousand entries runs as an OpenMP region whose workers then spin. Other dtypes
// convert in ATen.
lean_obj_res download(b_lean_obj_arg object) {
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  const size_t n = buffer->size;
  const auto bytes = checked_mul_size(n, sizeof(double), "FloatArray size overflow");
  if (n == 0) {
    lean_object* out = lean_mk_empty_float_array(lean_box(0));
    lean_sarray_set_size(out, 0);
    return out;
  }
  // Every step that can throw (the device read, the host copy, its check) runs before the Lean
  // array is allocated, so a failed download leaves nothing allocated behind.
  const auto value = torchlean::tensor(object);
  const bool own_dtype = value.scalar_type() == kDouble || value.scalar_type() == kFloat;
  const auto host = own_dtype ? host_copy(value) : host_copy(value, kDouble);
  TORCHLEAN_CHECK(static_cast<size_t>(host.numel()) == n && host.is_contiguous(),
                  "LibTorch download: the host copy is not the buffer's entries");
  lean_object* out = lean_mk_empty_float_array(lean_box(n));
  lean_sarray_set_size(out, n);
  double* target = lean_float_array_cptr(out);
  if (host.scalar_type() == kDouble) {
    std::memcpy(target, host.const_data_ptr<double>(), bytes);
  } else {
    const float* source = host.const_data_ptr<float>();
    for (size_t i = 0; i < n; ++i) target[i] = static_cast<double>(source[i]);
  }
  return out;
}

Tensor upload_bytes(b_lean_obj_arg object, ScalarType dtype, ScalarType source_dtype) {
  const auto host =
      host_words(object, source_dtype, "checkpoint payload length does not match its dtype");
  if (sixteen_bit(dtype)) {
    const auto narrow = narrowed(host, dtype);
    torchlean::profiler::counts.upload_bytes += torchlean::byte_size(narrow);
    return aten<"to.dtype_layout">(narrow, tensor_options{}.device(torchlean::device()), false,
                                   true);
  }
  return device_copy(host, dtype);
}

lean_obj_res download_bytes(b_lean_obj_arg object, ScalarType dtype) {
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  if (buffer->size == 0) return lean_alloc_sarray(1, 0, 0);
  return word_bytes(torchlean::tensor(object), dtype);
}

}  // namespace

namespace torchlean {

// Lean's `Dtype` constructor index: binary32, binary64, encoded (never a native tensor), binary16,
// bfloat16.
ScalarType scalar_type(uint8_t dtype) {
  switch (dtype) {
    case 0: return kFloat;
    case 1: return kDouble;
    case 3: return kHalf;
    case 4: return kBFloat16;
    default: fail("LibTorch: unsupported buffer dtype");
  }
}

bool sixteen_bit(ScalarType dtype) { return dtype == kHalf || dtype == kBFloat16; }

// The real dtypes a native buffer can hold.
bool native_real(ScalarType dtype) {
  return dtype == kFloat || dtype == kDouble || sixteen_bit(dtype);
}

// The Lean `Dtype` constructor index of a native buffer's dtype, inverse to `scalar_type`.
uint8_t dtype_code(ScalarType dtype) {
  switch (dtype) {
    case kFloat: return 0;
    case kDouble: return 1;
    case kHalf: return 3;
    case kBFloat16: return 4;
    default: fail("LibTorch: buffer holds an unsupported dtype");
  }
}

// The smallest positive normal value of a native real dtype.
double min_normal(ScalarType dtype) {
  switch (dtype) {
    case kFloat: return std::numeric_limits<float>::min();
    case kHalf: return std::ldexp(1.0, -14);
    case kBFloat16: return std::ldexp(1.0, -126);
    default: return std::numeric_limits<double>::min();
  }
}

// Convert a tensor to `dtype`, rounding binary64 entries once. ATen narrows binary64 to binary16
// and bfloat16 through binary32, which rounds twice. Rounding the binary32 step to odd instead
// (keep an inexact result's last bit set) makes the second rounding give the correctly rounded
// value, since binary32 has at least two more bits than either format.
Tensor host_words(b_lean_obj_arg bytes, ScalarType dtype, const char* what) {
  const size_t total = lean_sarray_size(bytes);
  const size_t width = element_size(dtype);
  TORCHLEAN_CHECK(total % width == 0 && total / width <= INT64_MAX, what);
  return host_view(lean_sarray_cptr(const_cast<lean_object*>(bytes)),
                   static_cast<int64_t>(total / width), dtype);
}

lean_obj_res word_bytes(const Tensor& x, std::optional<ScalarType> dtype) {
  const auto target = dtype.value_or(x.scalar_type());
  const size_t total = checked_mul_size(static_cast<size_t>(x.numel()), element_size(target),
                                        "byte size overflow");
  std::unique_ptr<lean_object, decltype(&lean_dec)> out(lean_alloc_sarray(1, total, total),
                                                        lean_dec);
  if (total) {
    const auto words = narrowed(x, target);
    count_download(words);
    aten<"copy_">(host_view(lean_sarray_cptr(out.get()), words.numel(), target), words, false);
  }
  return out.release();
}

Tensor narrowed(const Tensor& value, ScalarType dtype) {
  if (value.scalar_type() != kDouble || !sixteen_bit(dtype)) return aten<"to.dtype">(value, dtype);
  const auto single = aten<"contiguous">(aten<"to.dtype">(value, kFloat));
  const auto back = aten<"to.dtype">(single, kDouble);
  const auto word = aten<"view.dtype">(single, kInt);
  const auto inexact = aten<"logical_and">(aten<"ne.Tensor">(back, value),
                                           aten<"logical_not">(aten<"isnan">(value)));
  const auto even = aten<"eq.Tensor">(
      aten<"bitwise_and.Tensor">(word, scalar_for(word, std::int64_t{1})),
      scalar_for(word, std::int64_t{0}));
  // The neighbour toward the exact value: one word up in magnitude, or one down.
  const auto step = where(aten<"lt.Tensor">(aten<"abs">(back), aten<"abs">(value)),
                                       aten<"ones_like">(word), full_like(word, std::int64_t{-1}));
  const auto odd = where(aten<"logical_and">(inexact, even), add(word, step), word);
  return aten<"to.dtype">(aten<"view.dtype">(odd, kFloat), dtype);
}

// The tensor of a native buffer record, after the checks every reader makes: not released, of a
// native real dtype, with the record's number of entries.
static const Tensor& stored_tensor(const torchlean_cuda_buffer* buffer) {
  TORCHLEAN_CHECK(buffer->tensor.has_value(), "LibTorch: buffer has been released");
  const auto& value = *buffer->tensor;
  TORCHLEAN_CHECK(native_real(value.scalar_type()), "LibTorch: expected a real buffer");
  TORCHLEAN_CHECK(value.numel() == static_cast<int64_t>(buffer->size),
                  "LibTorch: buffer size disagrees with storage");
  return value;
}

// A buffer's tensor never requires gradients: the bridge never requests them, the entry points
// other than `of_handle` compute in no-grad mode, and the native tests check what they box.
Tensor tensor(b_lean_obj_arg object) {
  const auto& value = stored_tensor(torchlean_cuda_buffer_unbox(object));
  on(value);
  return value;
}

// `value` as one contiguous run; a tensor that already is one is kept as it is.
Tensor run_of(Tensor value) {
  if (value.dim() == 1 && value.is_contiguous()) return value;
  return aten<"contiguous">(torchlean::reshape(value, {-1}));
}

// The scalar count of a new buffer. `owned` and `encoded`, which make every buffer, reject a count
// that the `UInt32` of `Buffer.size` cannot represent.
size_t tape_count(uint64_t count) {
  TORCHLEAN_CHECK(count <= UINT32_MAX, "LibTorch: buffer scalar count exceeds UInt32");
  return static_cast<size_t>(count);
}

torchlean_cuda_buffer* owned(Tensor value) {
  TORCHLEAN_CHECK(value.defined() && native_real(value.scalar_type()),
                  "LibTorch: expected a real result");
  auto buffer = std::make_unique<torchlean_cuda_buffer>();
  buffer->tensor = run_of(std::move(value));
  buffer->size = tape_count(static_cast<uint64_t>(buffer->tensor->numel()));
  const auto bytes = checked_mul_size(buffer->size, buffer->tensor->element_size(),
                                      "LibTorch buffer byte size overflow");
  if (buffer->size != 0) payloads.add(bytes);
  return buffer.release();
}

lean_obj_res box(Tensor value) {
  return torchlean_cuda_buffer_box(owned(std::move(value)));
}

lean_obj_res encoded(Tensor value, b_lean_obj_arg format, size_t width) {
  TORCHLEAN_CHECK(value.scalar_type() == kByte && width > 0 &&
                  value.numel() % width == 0, "encoded buffer: invalid storage extent");
  const size_t count = tape_count(static_cast<uint64_t>(value.numel()) / width);
  auto buffer = std::make_unique<torchlean_cuda_buffer>();
  buffer->tensor = run_of(std::move(value));
  buffer->size = count;
  buffer->width = width;
  buffer->format = format;
  lean_inc(format);
  if (buffer->size) payloads.add(nbytes(*buffer->tensor));
  return torchlean_cuda_buffer_box(buffer.release());
}

bool same_format(b_lean_obj_arg x, b_lean_obj_arg y) {
  if (x == nullptr || y == nullptr) return x == y;
  const unsigned fields = lean_ctor_num_objs(x);
  if (fields != lean_ctor_num_objs(y)) return false;
  for (unsigned i = 0; i < fields; ++i)
    if (!lean_nat_eq(lean_ctor_get(x, i), lean_ctor_get(y, i))) return false;
  const unsigned encoding = fields * sizeof(void*);
  return lean_ctor_get_uint8(x, encoding) == lean_ctor_get_uint8(y, encoding);
}

bool is_buffer(b_lean_obj_arg object) {
  return !lean_is_scalar(object) && lean_is_external(object) &&
         lean_get_external_class(object) == buffer_class();
}

lean_obj_res box_as(Tensor value, lean_object* format, size_t width) {
  return format ? encoded(std::move(value), format, width) : box(std::move(value));
}

// The entries of a Lean `Array` of naturals below 2^63 or Booleans, which Lean stores as boxed
// scalars (`false` and `true` as 0 and 1).
std::vector<int64_t> naturals(b_lean_obj_arg object) {
  TORCHLEAN_CHECK(lean_is_array(const_cast<lean_object*>(object)),
                  "LibTorch upload: expected an Array of naturals");
  const size_t n = lean_array_size(object);
  std::vector<int64_t> values(n);
  for (size_t i = 0; i < n; ++i) {
    auto* entry = lean_array_get_core(object, i);
    TORCHLEAN_CHECK(lean_is_scalar(entry), "LibTorch upload: an index is too large");
    values[i] = static_cast<int64_t>(lean_unbox(entry));
  }
  return values;
}

// The helper threads that `split_entries` may run at once in the process, and those running.
constexpr size_t kStagingHelpers = 3;
// Below this many entries a staging loop runs on the calling thread alone.
constexpr size_t kSplitEntries = size_t{1} << 20;
std::atomic<size_t> staging_helpers{0};

// Up to `want` helper threads from the process's budget, which `release_helpers` returns.
size_t take_helpers(size_t want) {
  size_t running = staging_helpers.load(std::memory_order_relaxed);
  while (true) {
    const size_t got = std::min(want, kStagingHelpers - std::min(running, kStagingHelpers));
    if (got == 0) return 0;
    if (staging_helpers.compare_exchange_weak(running, running + got, std::memory_order_relaxed))
      return got;
  }
}

void release_helpers(size_t count) {
  staging_helpers.fetch_sub(count, std::memory_order_relaxed);
}

// `body(begin, end)` on contiguous pieces covering `[0, n)` once each. A loop of at least
// `kSplitEntries` entries is cut into up to `kStagingHelpers + 1` pieces of at least a quarter of
// that, the first run by the calling thread and the others by helper threads, which are joined
// before this returns and keep no state, so nothing spins between uploads. The helpers count
// against a process-wide budget, so concurrent uploads (the device threads of a data-parallel step)
// share it, and a piece without a helper (budget spent, or a thread that could not start) runs on
// the calling thread. A helper starts in the calling thread's floating-point environment (POSIX
// `pthread_create`), the export's (`HostFloatMode`), so it converts as the calling thread does.
// `body` must write each entry from its own source entries only: the result is then the same for
// every cut. Staging is bound by memory bandwidth, which one thread does not reach: narrowing
// 9.08 M binary64 values to binary32 took 11.9 ms on one thread and 4.7 ms on four, on the host of
// an A100 machine under load.
template <class Body>
void split_entries(size_t n, const Body& body) {
  const size_t wanted =
      n < kSplitEntries ? 0 : std::min(kStagingHelpers, n / (kSplitEntries / 4) - 1);
  const size_t helpers = wanted == 0 ? 0 : take_helpers(wanted);
  if (helpers == 0) {
    body(size_t{0}, n);
    return;
  }
  // Returned to the budget on every exit, after the threads below are joined.
  struct Reserved {
    size_t count;
    ~Reserved() { release_helpers(count); }
  } reserved{helpers};
  const size_t pieces = helpers + 1;
  const size_t piece = (n + pieces - 1) / pieces;
  std::vector<std::thread> threads;
  // Every started thread is joined before its piece's source and target can go, also when a
  // later step throws.
  struct Joined {
    std::vector<std::thread>& threads;
    ~Joined() {
      for (auto& thread : threads)
        if (thread.joinable()) thread.join();
    }
  } joined{threads};
  for (size_t k = 1; k < pieces; ++k) {
    const size_t begin = std::min(n, k * piece);
    const size_t end = std::min(n, begin + piece);
    // A thread that cannot start (its stack, or the allocation of its call) leaves its piece to
    // the calling thread.
    bool started = false;
    try {
      threads.emplace_back([&body, begin, end] { body(begin, end); });
      started = true;
    } catch (...) {
    }
    if (!started) body(begin, end);
  }
  body(size_t{0}, std::min(n, piece));
}

bool is_binary32_array(b_lean_obj_arg object) {
  auto* bytes = const_cast<lean_object*>(object);
  return !lean_is_scalar(bytes) && lean_is_sarray(bytes) && lean_sarray_elem_size(bytes) == 1 &&
         lean_sarray_size(bytes) % sizeof(float) == 0;
}

size_t host_count(b_lean_obj_arg object, HostKind kind) {
  switch (kind) {
    case HostKind::floats: return lean_sarray_size(object);
    case HostKind::naturals: return lean_array_size(object);
    case HostKind::binary32: return lean_sarray_size(object) / sizeof(float);
  }
  fail("LibTorch upload: unknown host array");
}

// Staging runs in plain loops wherever the conversion is a C cast, on the calling thread and, for a
// large array, on helper threads it joins (`split_entries`): an ATen host copy of more than a few
// thousand entries runs as an OpenMP region, whose workers then spin waiting for the next one,
// taking host cores from every thread of the process (the device threads of a data-parallel step
// among them) at every upload. The values are those of the ATen copy: a binary64 value cast to
// binary32 rounds to nearest, ties to even, as ATen's copy kernel casts it.
void stage(b_lean_obj_arg object, ScalarType dtype, Tensor& into, HostKind kind) {
  const bool plain = into.is_contiguous() && !into.is_cuda();
  if (kind == HostKind::binary32) {
    // The words an upload of the widened `FloatArray` stages: a binary32 staging copies the values,
    // whose NaNs are the canonical quiet one (`Float32Array`), a binary64 staging takes the exact
    // widening, and any other dtype rounds that widening once.
    const size_t n = host_count(object, kind);
    const float* source =
        reinterpret_cast<const float*>(lean_sarray_cptr(const_cast<lean_object*>(object)));
    if (plain && static_cast<size_t>(into.numel()) == n && into.scalar_type() == kFloat) {
      float* target = static_cast<float*>(into.mutable_data_ptr());
      split_entries(n, [source, target](size_t begin, size_t end) {
        if (end != begin)
          std::memcpy(target + begin, source + begin, (end - begin) * sizeof(float));
      });
      return;
    }
    std::vector<double> widened(n);
    double* const wide = widened.data();
    split_entries(n, [source, wide](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i)
        wide[i] = static_cast<double>(source[i]);
    });
    if (plain && static_cast<size_t>(into.numel()) == n && into.scalar_type() == kDouble) {
      if (n != 0) std::memcpy(into.mutable_data_ptr(), widened.data(), n * sizeof(double));
      return;
    }
    const auto host = host_view(widened.data(), static_cast<int64_t>(n), kDouble);
    if (sixteen_bit(dtype)) aten<"copy_">(into, narrowed(host, dtype));
    else aten<"copy_">(into, host);
    return;
  }
  if (kind == HostKind::naturals) {
    auto values = naturals(object);
    if (values.empty()) return;
    if (plain && into.scalar_type() == kLong &&
        static_cast<size_t>(into.numel()) == values.size()) {
      std::memcpy(into.mutable_data_ptr(), values.data(), values.size() * sizeof(int64_t));
      return;
    }
    aten<"copy_">(into, host_view(values.data(), static_cast<int64_t>(values.size()), kLong));
    return;
  }
  const size_t n = lean_sarray_size(object);
  double* source = lean_float_array_cptr(object);
  if (plain && static_cast<size_t>(into.numel()) == n &&
      (into.scalar_type() == kDouble || into.scalar_type() == kFloat)) {
    if (into.scalar_type() == kDouble) {
      double* target = static_cast<double*>(into.mutable_data_ptr());
      split_entries(n, [source, target](size_t begin, size_t end) {
        if (end != begin)
          std::memcpy(target + begin, source + begin, (end - begin) * sizeof(double));
      });
    } else {
      float* target = static_cast<float*>(into.mutable_data_ptr());
      split_entries(n, [source, target](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) target[i] = static_cast<float>(source[i]);
      });
    }
    return;
  }
  const auto host = host_view(source, static_cast<int64_t>(n), kDouble);
  // The 16-bit formats round once on the host and copy two bytes per value.
  if (sixteen_bit(dtype)) aten<"copy_">(into, narrowed(host, dtype));
  else aten<"copy_">(into, host);
}

Tensor upload_naturals(b_lean_obj_arg object, ScalarType dtype) {
  TORCHLEAN_CHECK(lean_is_array(const_cast<lean_object*>(object)),
                  "LibTorch upload: expected an Array of naturals");
  return upload_entries(object, dtype, lean_array_size(object), HostKind::naturals);
}

void drop(torchlean_cuda_buffer* buffer) { (void)drop_data(buffer); }

void poison(torchlean_cuda_buffer* buffer) {
  if (!buffer) return;
  const size_t size = buffer->size;
  (void)drop_data(buffer);
  buffer->size = size;
}

// The bytes of `run` for another buffer. A tensor that spans its whole storage is shared, and a
// copy would hold the same bytes at an address aligned like any allocation. Sharing is sound only
// under the backend's rule that no native operation writes into a buffer it is given
// (csrc/libtorch/README.md, docs/TRUST_BOUNDARIES.md), which every export must keep. Part of a
// larger allocation is copied, so the new buffer neither keeps that allocation alive nor reads at
// an offset, which ATen's vectorized reductions split differently.
Tensor share(const Tensor& run) {
  int64_t storage_bytes = 0;
  check(aoti_torch_get_storage_size(run.get(), &storage_bytes));
  if (run.storage_offset() == 0 && nbytes(run) == static_cast<size_t>(storage_bytes)) return run;
  return aten<"clone">(run);
}

}  // namespace torchlean

extern "C" torchlean_cuda_buffer* torchlean_cuda_buffer_unbox(b_lean_obj_arg object) {
  torchlean::require(lean_is_external(object), "LibTorch: expected an external buffer");
  TORCHLEAN_CHECK(lean_get_external_class(object) == buffer_class(),
                  "LibTorch: external object is not a tensor buffer");
  return static_cast<torchlean_cuda_buffer*>(lean_get_external_data(object));
}

extern "C" lean_obj_res torchlean_cuda_buffer_box(torchlean_cuda_buffer* buffer) {
  auto* result = lean_alloc_external(buffer_class(), buffer);
  wrappers.add(1);
  return result;
}

extern "C" void torchlean_cuda_buffer_drop_unboxed(torchlean_cuda_buffer* buffer) {
  if (!buffer) return;
  release_data(buffer);
  if (buffer->format) lean_dec(buffer->format);
  delete buffer;
}

// Ownership counters are relaxed atomic loads, so reading them never initializes CUDA.
#define TORCHLEAN_COUNTER(NAME, VALUE)                                             \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_##NAME() {                     \
    return lean_io_result_mk_ok(                                                   \
        lean_box_uint64((VALUE).load(std::memory_order_relaxed)));                 \
  }
TORCHLEAN_COUNTER(allocator_live_bytes, payloads.live)
TORCHLEAN_COUNTER(allocator_peak_bytes, payloads.peak)
TORCHLEAN_COUNTER(allocator_alloc_count, payloads.created)
TORCHLEAN_COUNTER(allocator_free_count, payloads.retired)
TORCHLEAN_COUNTER(wrapper_live_count, wrappers.live)
TORCHLEAN_COUNTER(wrapper_peak_count, wrappers.peak)
TORCHLEAN_COUNTER(wrapper_alloc_count, wrappers.created)
TORCHLEAN_COUNTER(wrapper_finalize_count, wrappers.retired)
#undef TORCHLEAN_COUNTER

// The count fits: `tape_count` checked it when the buffer was made.
extern "C" LEAN_EXPORT uint32_t torchlean_cuda_buffer_size(b_lean_obj_arg object) {
  return static_cast<uint32_t>(torchlean_cuda_buffer_unbox(object)->size);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_size_io(b_lean_obj_arg object) {
  return lean_io_result_mk_ok(lean_box_uint32(torchlean_cuda_buffer_size(object)));
}

extern "C" LEAN_EXPORT uint32_t torchlean_cuda_buffer_release(b_lean_obj_arg object) {
  return release_data(torchlean_cuda_buffer_unbox(object)) ? 1 : 0;
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_release_io(
    b_lean_obj_arg object) {
  return lean_io_result_mk_ok(lean_box_uint32(torchlean_cuda_buffer_release(object)));
}

// For native tests built against ATen (`torchlean_libtorch.h`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_handle(AtenTensorHandle handle) {
  return torchlean::box(Tensor(handle));
}

// The handle stays valid while the buffer is live: the tensor returned here shares it.
extern "C" LEAN_EXPORT AtenTensorHandle torchlean_cuda_buffer_handle(b_lean_obj_arg object) {
  return torchlean::tensor(object).get();
}

// Parentheses keep argument lists intact while expanding the signature macros.
#define TORCHLEAN_ARGUMENTS(...) __VA_ARGS__
#define TORCHLEAN_CONSTRUCTOR(NAME, PARAMETERS, ARGUMENTS, EXPRESSION)              \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_##NAME PARAMETERS {     \
    TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_##NAME, TORCHLEAN_ARGUMENTS ARGUMENTS);  \
    return torchlean::invoke([&] { return torchlean::box(EXPRESSION); });             \
  }                                                                               \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_##NAME##_io PARAMETERS { \
    TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_##NAME##_io, TORCHLEAN_ARGUMENTS ARGUMENTS); \
    return io([&] { return torchlean::box(EXPRESSION); });                            \
  }
TORCHLEAN_CONSTRUCTOR(zeros, (uint32_t n, uint8_t dtype), (n, dtype),
                     aten<"zeros">({n}, torchlean::options().dtype(scalar_type(dtype))))
TORCHLEAN_CONSTRUCTOR(full, (uint32_t n, double v, uint8_t dtype), (n, v, dtype),
                     full({n}, rounded(v, scalar_type(dtype)),
                          torchlean::options().dtype(scalar_type(dtype))))
#undef TORCHLEAN_CONSTRUCTOR
#undef TORCHLEAN_ARGUMENTS

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_float_array(b_lean_obj_arg object,
                                                                         uint8_t dtype) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_of_float_array, object, dtype);
  return torchlean::invoke([&] { return torchlean::box(upload(object, scalar_type(dtype))); });
}

// `Buffer.ofFloatArrayIO` and `Buffer.ofBinary32ArrayIO`, the second of a `Float32Array`. With `resident`, an upload that fits the budget goes through the device cache
// by identity (`device_cache::resident`) and is not part of a replay region; otherwise it is a
// plain upload, replayable.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_float_array_io(b_lean_obj_arg object,
                                                                            uint8_t dtype,
                                                                            uint8_t resident) {
  if (resident && device_cache::fits(object, dtype, HostKind::floats)) {
    const torchlean::replay::Depth outside;
    return io([&] {
      return torchlean::box(
          device_cache::resident(object, scalar_type(dtype), HostKind::floats));
    });
  }
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_of_float_array_io, object, dtype, resident);
  return io([&] { return torchlean::box(upload(object, scalar_type(dtype))); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_binary32_array_io(
    b_lean_obj_arg object, uint8_t dtype, uint8_t resident) {
  if (resident && torchlean::is_binary32_array(object) &&
      device_cache::fits(object, dtype, HostKind::binary32)) {
    const torchlean::replay::Depth outside;
    return io([&] {
      return torchlean::box(
          device_cache::resident(object, scalar_type(dtype), HostKind::binary32));
    });
  }
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_of_binary32_array_io, object, dtype, resident);
  return io([&] { return torchlean::box(upload_binary32(object, scalar_type(dtype))); });
}

// A constant's values and a mask through the device cache (`device_cache::constant`). Both are
// replayable uploads: inside a region they are plain staged uploads.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_constant_io(b_lean_obj_arg object,
                                                                         uint8_t dtype) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_of_constant_io, object, dtype);
  return io([&] {
    return torchlean::box(device_cache::constant(object, scalar_type(dtype), HostKind::floats));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_mask(b_lean_obj_arg object,
                                                                  uint8_t dtype) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_of_mask, object, dtype);
  return torchlean::invoke([&] {
    return torchlean::box(device_cache::constant(object, scalar_type(dtype), HostKind::naturals));
  });
}

// The device cache's budget, its entries and their device bytes (`LibTorch.DeviceCache`). They read
// and set the bridge's own state, so a replay region does not see them.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_device_cache_budget() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return lean_io_result_mk_ok(
      lean_box_uint64(device_cache::budget.load(std::memory_order_relaxed)));
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_device_cache_set_budget(uint64_t bytes) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([&] {
    device_cache::set_budget(static_cast<size_t>(std::min<uint64_t>(bytes, SIZE_MAX)));
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_device_cache_entries() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return lean_io_result_mk_ok(lean_box_uint64(device_cache::size().first));
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_device_cache_bytes() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return lean_io_result_mk_ok(lean_box_uint64(device_cache::size().second));
}

// The key comes as its halves (`key_halves`), uploaded also where a mask needs no draw (`p` at
// most 0 or at least 1): a replay compares a host array that a call does not upload by its values.
// A binary32 or binary64 draw runs as one kernel (`fused_draws`), a 16-bit one through the ATen ops
// of `uniform` and `bernoulli`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_rand_uniform_io(
    uint32_t n, b_lean_obj_arg key, uint8_t dtype) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_rand_uniform_io, n, key, dtype);
  return io([&] {
    const auto type = scalar_type(dtype);
    const auto words = key_halves(key);
    return torchlean::box(fused_draw_dtype(type) ? fused_draws(n, words, type, std::nullopt)
                                                 : uniform(n, device_key(words), type));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_bernoulli_mask_io(
    uint32_t n, double p, b_lean_obj_arg key, uint8_t dtype) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_bernoulli_mask_io, n, p, key, dtype);
  return io([&] {
    const auto type = scalar_type(dtype);
    const auto words = key_halves(key);
    const double rounded_p = rounded(p, type);
    if (fused_draw_dtype(type) && rounded_p > 0.0 && 1.0 > rounded_p)
      return torchlean::box(fused_draws(n, words, type, rounded_p));
    return torchlean::box(bernoulli(n, p, device_key(words), type));
  });
}

// A buffer's dtype, read from its record (`torchlean::state`), with the checks of `tensor`.
extern "C" LEAN_EXPORT uint8_t torchlean_cuda_buffer_dtype(b_lean_obj_arg object) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return torchlean::state([&]() -> uint8_t {
    const auto* buffer = torchlean_cuda_buffer_unbox(object);
    if (buffer->format) {
      TORCHLEAN_CHECK(buffer->tensor.has_value(), "encoded buffer: released handle");
      return 2;
    }
    return dtype_code(torchlean::stored_tensor(buffer).scalar_type());
  });
}

// The device that holds a buffer's storage, a CUDA index or `host_index`, read from its record
// (`torchlean::state`).
extern "C" LEAN_EXPORT uint32_t torchlean_cuda_buffer_device(b_lean_obj_arg object) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return torchlean::state([&]() -> uint32_t {
    const auto* buffer = torchlean_cuda_buffer_unbox(object);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "device: released buffer");
    return static_cast<uint32_t>(torchlean::index_of(*buffer->tensor));
  });
}

namespace {

// Whether a buffer's values are copied between devices to reach device `index`.
bool crosses(b_lean_obj_arg object, uint32_t index) {
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  return buffer->tensor && index_of(*buffer->tensor) != static_cast<int32_t>(index);
}

}  // namespace

// The buffer's values on device `index`, a CUDA index or `host_index`, in the same dtype or format:
// the buffer's own bytes when it is there already (`share`), else a copy of them between the
// devices, which does no arithmetic (`copy_between_devices`: it waits only for the work queued on
// the source's device, and the later work of either device waits for it). The copy is an island of
// a replay region, as it works on both devices' streams.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_device(
    b_lean_obj_arg object, uint32_t index) {
  TORCHLEAN_REPLAY_CALL(false, crosses(object, index), torchlean_cuda_buffer_to_device, object,
                        index);
  return torchlean::invoke([&] {
    const auto target = static_cast<int32_t>(index);
    TORCHLEAN_CHECK(target == host_index || index < static_cast<uint32_t>(device_count()),
                    "toDevice: CUDA device ", index, " does not exist");
    const auto* buffer = torchlean_cuda_buffer_unbox(object);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "toDevice: released buffer");
    const auto& source = *buffer->tensor;
    auto value = torchlean::index_of(source) == target ? torchlean::share(source)
                                                       : copy_between_devices(source, target);
    return buffer->format ? torchlean::encoded(value, buffer->format, buffer->width)
                          : torchlean::box(value);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_fail(b_lean_obj_arg message) {
  return torchlean::invoke([&]() -> lean_obj_res {
    fail(lean_string_cstr(message));
  });
}

namespace {

// `count` zeros in the complete scalar format of `reference`.
lean_obj_res zeros_like(b_lean_obj_arg reference, uint32_t count) {
  auto* buffer = torchlean_cuda_buffer_unbox(reference);
  TORCHLEAN_CHECK(buffer->tensor.has_value(), "zeros: released buffer");
  const uint64_t width = buffer->format ? buffer->width : 1;
  TORCHLEAN_CHECK(width > 0 && count <= INT64_MAX / width, "zeros: invalid extent");
  auto value = aten<"zeros">({static_cast<int64_t>(count * width)},
                             torchlean::options(*buffer->tensor));
  return buffer->format ? torchlean::encoded(value, buffer->format, width) : torchlean::box(value);
}

// `count` entries of `v`, rounded once to the dtype of the native buffer `reference`, on the device
// of `reference`: ATen's `full` with the options of `reference`, the dtype and device `full_like`
// takes, at a count of the caller's. An encoded buffer is refused (`tensor`).
lean_obj_res filled_like(b_lean_obj_arg reference, double v, uint32_t count) {
  const auto value = torchlean::tensor(reference);
  return torchlean::box(full({static_cast<int64_t>(count)}, rounded(v, value.scalar_type()),
                             torchlean::options(value)));
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_full_like(
    b_lean_obj_arg reference, double v, uint32_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_full_like, reference, v, count);
  return torchlean::invoke([&] { return filled_like(reference, v, count); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_full_like_io(
    b_lean_obj_arg reference, double v, uint32_t count) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_full_like_io, reference, v, count);
  return io([&] { return filled_like(reference, v, count); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_zeros_like(
    b_lean_obj_arg reference, uint32_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_zeros_like, reference, count);
  return torchlean::invoke([&] { return zeros_like(reference, count); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_zeros_like_io(
    b_lean_obj_arg reference, uint32_t count) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_zeros_like_io, reference, count);
  return io([&] { return zeros_like(reference, count); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_copy(b_lean_obj_arg reference) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_copy, reference);
  return torchlean::invoke([&] {
    auto* buffer = torchlean_cuda_buffer_unbox(reference);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "copy: released buffer");
    auto value = torchlean::share(*buffer->tensor);
    return buffer->format ? torchlean::encoded(value, buffer->format, buffer->width)
                          : torchlean::box(value);
  });
}

// A buffer with storage of its own (ATen `clone`), never shared with `reference`'s, so that holding
// it keeps no other allocation, such as a replay's, alive.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_clone(b_lean_obj_arg reference) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_clone, reference);
  return torchlean::invoke([&] {
    auto* buffer = torchlean_cuda_buffer_unbox(reference);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "clone: released buffer");
    auto value = torchlean::aten<"clone">(*buffer->tensor);
    return buffer->format ? torchlean::encoded(value, buffer->format, buffer->width)
                          : torchlean::box(value);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_duplicate(b_lean_obj_arg reference) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_duplicate, reference);
  return torchlean::invoke([&] {
    auto* buffer = torchlean_cuda_buffer_unbox(reference);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "duplicate: released buffer");
    const auto value = torchlean::share(*buffer->tensor);
    auto* result = lean_alloc_ctor(0, 2, 0);
    for (unsigned i = 0; i < 2; ++i)
      lean_ctor_set(result, i, buffer->format
        ? torchlean::encoded(value, buffer->format, buffer->width) : torchlean::box(value));
    return result;
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_float_array(b_lean_obj_arg object) {
  TORCHLEAN_ISLAND(torchlean_cuda_buffer_to_float_array, object);
  return torchlean::invoke([&] { return download(object); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_float_array_io(b_lean_obj_arg object) {
  TORCHLEAN_ISLAND_IO(torchlean_cuda_buffer_to_float_array_io, object);
  return io([&] { return download(object); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_format(b_lean_obj_arg object) {
  auto* buffer = torchlean_cuda_buffer_unbox(object);
  if (!buffer->format) return lean_box(0);
  auto* result = lean_alloc_ctor(1, 1, 0);
  lean_inc(buffer->format);
  lean_ctor_set(result, 0, buffer->format);
  return result;
}

namespace {

// A new encoded buffer of the complete words `bytes` of `width` bytes in `format`.
lean_obj_res upload_encoded(b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width) {
  TORCHLEAN_CHECK(width && lean_sarray_size(bytes) % width == 0,
                  "encoded buffer: truncated scalar word");
  return torchlean::encoded(upload_bytes(bytes, kByte, kByte), format, width);
}

// The complete words of an encoded buffer, signed zeros and exceptional encodings included.
// With `width` set, a buffer stored in words of another width is rejected, empty or not, as the
// configured kernels reject it.
lean_obj_res download_encoded(b_lean_obj_arg object, std::optional<uint64_t> width = {}) {
  auto* buffer = torchlean_cuda_buffer_unbox(object);
  TORCHLEAN_CHECK(buffer->format && buffer->tensor, "encoded buffer: invalid handle");
  TORCHLEAN_CHECK(!width || buffer->width == *width,
                  "encoded buffer: incompatible input storage");
  return word_bytes(*buffer->tensor);
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_encoded_io(
    b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width) {
  return io([&] { return upload_encoded(bytes, format, width); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_encoded_io(
    b_lean_obj_arg object) {
  return io([&] { return download_encoded(object); });
}

// The pure forms, for the host arithmetic of configured formats. Not replayable: a region that
// reaches either goes on call by call.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_encoded(
    b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width) {
  return torchlean::invoke([&] { return upload_encoded(bytes, format, width); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_encoded(
    b_lean_obj_arg object, uint64_t width) {
  return torchlean::invoke([&] { return download_encoded(object, width); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_bytes_io(
    b_lean_obj_arg object, uint8_t dtype) {
  return io([&] { return download_bytes(object, scalar_type(dtype)); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_bytes_io(
    b_lean_obj_arg object, uint8_t dtype, uint8_t source) {
  return io([&] {
    return torchlean::box(upload_bytes(object, scalar_type(dtype), scalar_type(source)));
  });
}

