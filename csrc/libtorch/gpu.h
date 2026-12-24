#pragma once

// The GPU runtime under the bridge's own device calls: the CUDA driver API, or the HIP runtime when
// the bridge is built for ROCm (`TORCHLEAN_ROCM`, set by `-Krocm=true`), or none, whose every call
// fails, when it is built for the CPU alone (`TORCHLEAN_CPU`, set by `-Klibtorch=true`; the CPU
// itself is `host.h`). The callers are the
// launcher of generated kernels and the copies between devices (`kernels.cpp`), the replay's
// streams, graphs and events (`replay_log.h`) and the profiler's timed events (`controls.cpp`);
// torch's own work goes through torch. Each name is one call of each runtime with the same
// arguments and meaning, and the comments say where the two differ. Runtime compilation is
// `compiler.h`.
#if defined(TORCHLEAN_ROCM)
#include <hip/hip_runtime_api.h>
#include <hip/hip_version.h>
#elif !defined(TORCHLEAN_CPU)
#include <cuda.h>
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace torchlean __attribute__((visibility("hidden"))) {
namespace gpu {

#if defined(TORCHLEAN_ROCM)

using status = hipError_t;
inline constexpr status ok = hipSuccess;
// HIP has no context to retain: a thread's calls, torch's among them, go to its current device, so
// a device's index stands for its context.
using context = int;
using module = hipModule_t;
using function = hipFunction_t;
using stream = hipStream_t;
using event = hipEvent_t;
using graph = hipGraph_t;
using graph_exec = hipGraphExec_t;
using address = hipDeviceptr_t;
using capture_status = hipStreamCaptureStatus;
inline constexpr capture_status not_capturing = hipStreamCaptureStatusNone;
inline constexpr capture_status capturing = hipStreamCaptureStatusActive;
// The runtime's name in messages, and its device API's.
inline constexpr char platform[] = "HIP";
inline constexpr char driver[] = "HIP runtime";
// The resolution of an event timer's elapsed time, in nanoseconds: HIP documents about one
// microsecond for `hipEventElapsedTime`.
inline constexpr std::uint64_t timer_resolution_ns = 1000;
// The release of the runtime's headers the bridge is built with.
inline constexpr int release_major = HIP_VERSION_MAJOR;
inline constexpr int release_minor = HIP_VERSION_MINOR;

inline const char* message(status error) { return hipGetErrorString(error); }
inline status count(int* devices) {
  const auto result = hipInit(0);
  return result != hipSuccess ? result : hipGetDeviceCount(devices);
}
inline status retain(context* result, std::int32_t index) {
  if (const auto initialized = hipInit(0); initialized != hipSuccess) return initialized;
  *result = index;
  return hipSuccess;
}
inline status set_current(context device) { return hipSetDevice(device); }
inline status capability(int* major, int* minor, std::int32_t index) {
  if (const auto result = hipDeviceGetAttribute(major, hipDeviceAttributeComputeCapabilityMajor,
                                                index);
      result != hipSuccess)
    return result;
  return hipDeviceGetAttribute(minor, hipDeviceAttributeComputeCapabilityMinor, index);
}
// The architecture hipRTC compiles for: the device's full target name, with its features, such as
// `gfx950:sramecc+:xnack-`.
inline status architecture(std::string* result, std::int32_t index) {
  hipDeviceProp_t properties{};
  if (const auto read = hipGetDeviceProperties(&properties, index); read != hipSuccess) return read;
  *result = properties.gcnArchName;
  return hipSuccess;
}
// The largest grid extent of device `index` along x, in blocks.
inline status grid_dimension(std::uint64_t* blocks, std::int32_t index) {
  int extent = 0;
  const auto result = hipDeviceGetAttribute(&extent, hipDeviceAttributeMaxGridDimX, index);
  *blocks = static_cast<std::uint64_t>(extent);
  return result;
}
// The most blocks of `threads` threads a launch may have on a device whose grid dimension is
// `dimension`: HIP counts a launch's threads in 32 bits.
inline std::uint64_t grid_extent(std::uint64_t dimension, std::uint64_t threads) {
  return std::min<std::uint64_t>(dimension, UINT32_MAX / threads);
}
// The driver's version, which a cached module's key names (`disk::key` in kernels.cpp).
inline status driver_version(int* version) { return hipDriverGetVersion(version); }
inline status synchronize() { return hipDeviceSynchronize(); }
inline status memory(std::size_t* free, std::size_t* total) { return hipMemGetInfo(free, total); }
// Unloads `loaded` once the work of device `device` is done; the calling thread's device stays.
// Not during a stream capture on the calling thread or on `device`, as CUDA's `unload` below.
inline void unload(context device, module loaded) {
  int previous = 0;
  if (hipGetDevice(&previous) != hipSuccess || hipSetDevice(device) != hipSuccess) return;
  (void)hipDeviceSynchronize();
  (void)hipModuleUnload(loaded);
  (void)hipSetDevice(previous);
}
inline status load(module* result, const void* image) { return hipModuleLoadData(result, image); }
inline status find(function* result, module loaded, const char* name) {
  return hipModuleGetFunction(result, loaded, name);
}
inline status block_limit(int* threads, function kernel) {
  return hipFuncGetAttribute(threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel);
}
inline status launch(function kernel, unsigned blocks, unsigned threads, stream queue,
                     void** arguments) {
  return hipModuleLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, queue, arguments, nullptr);
}
inline status copy_from_host(address target, const void* source, std::size_t bytes, stream queue) {
  return hipMemcpyHtoDAsync(target, source, bytes, queue);
}
inline status copy(address target, address source, std::size_t bytes, stream queue) {
  return hipMemcpyDtoDAsync(target, source, bytes, queue);
}
// A copy on `queue`, a stream of the device of `target_device`, from memory of the device of
// `source_device` to memory of the device of `target_device`, without staging through the host
// where the target has direct access to the source's memory.
inline status copy_peer(address target, context target_device, address source,
                        context source_device, std::size_t bytes, stream queue) {
  return hipMemcpyPeerAsync(target, target_device, source, source_device, bytes, queue);
}
inline status fill(address target, unsigned char value, std::size_t bytes, stream queue) {
  return hipMemsetD8Async(target, value, bytes, queue);
}
inline status stream_synchronize(stream queue) { return hipStreamSynchronize(queue); }
inline status create(stream* result) {
  return hipStreamCreateWithFlags(result, hipStreamNonBlocking);
}
inline status destroy(stream queue) { return hipStreamDestroy(queue); }
inline status begin_capture(stream queue) {
  return hipStreamBeginCapture(queue, hipStreamCaptureModeThreadLocal);
}
inline status end_capture(stream queue, graph* result) {
  return hipStreamEndCapture(queue, result);
}
inline status capture_info(stream queue, capture_status* state, std::uint64_t* id) {
  unsigned long long value = 0;
  const auto result = hipStreamGetCaptureInfo(queue, state, &value);
  *id = value;
  return result;
}
inline status is_capturing(stream queue, capture_status* state) {
  return hipStreamIsCapturing(queue, state);
}
inline status nodes(graph captured, std::size_t* count) {
  return hipGraphGetNodes(captured, nullptr, count);
}
inline status instantiate(graph_exec* result, graph captured) {
  return hipGraphInstantiateWithFlags(
      result, captured,
      // HIP 7.2 accepts each of these flags alone but rejects the pair with hipErrorInvalidValue
      // (checked on an MI355X); node priority is only a scheduling hint, so keep the auto-free.
      hipGraphInstantiateFlagAutoFreeOnLaunch);
}
inline status destroy(graph captured) { return hipGraphDestroy(captured); }
inline status destroy(graph_exec exec) { return hipGraphExecDestroy(exec); }
inline status launch(graph_exec exec, stream queue) { return hipGraphLaunch(exec, queue); }
inline status create(event* result) {
  return hipEventCreateWithFlags(result, hipEventDisableTiming);
}
// A timed event, which the profiler's marks record (`controls.cpp`); `create` makes the untimed
// events of the replays, which cost less to record.
inline status create_timed(event* result) {
  return hipEventCreateWithFlags(result, hipEventDefault);
}
// The milliseconds from `from` to `to`, two complete timed events of one device.
inline status elapsed(float* ms, event from, event to) { return hipEventElapsedTime(ms, from, to); }
inline status destroy(event done) { return hipEventDestroy(done); }
inline status record(event done, stream queue) { return hipEventRecord(done, queue); }
// The work queued on `queue` after this call waits for the work `done` was last recorded after,
// on any device.
inline status wait(stream queue, event done) { return hipStreamWaitEvent(queue, done, 0); }
inline status event_synchronize(event done) { return hipEventSynchronize(done); }

// Errors of an operation that a stream capture does not allow, or of memory for the graph.
inline bool capture_error(status error) {
  switch (error) {
    case hipErrorStreamCaptureUnsupported:
    case hipErrorStreamCaptureInvalidated:
    case hipErrorStreamCaptureMerge:
    case hipErrorStreamCaptureUnmatched:
    case hipErrorStreamCaptureUnjoined:
    case hipErrorStreamCaptureIsolation:
    case hipErrorStreamCaptureImplicit:
    case hipErrorStreamCaptureWrongThread:
    case hipErrorCapturedEvent:
    case hipErrorOutOfMemory:
      return true;
    default:
      return false;
  }
}

// The last error of the runtime on this thread, which reading clears. The bridge calls the HIP
// runtime that torch runs on, so the error torch's calls left is this one.
inline status take_runtime_error() { return hipGetLastError(); }

#elif defined(TORCHLEAN_CPU)

using status = int;
inline constexpr status ok = 0;
using context = void*;
using module = void*;
using function = void*;
using stream = void*;
using event = void*;
using graph = void*;
struct graph_exec {
  graph_exec(std::nullptr_t = nullptr) {}
  explicit operator bool() const { return false; }
};
using address = std::uintptr_t;
using capture_status = int;
inline constexpr capture_status not_capturing = 0, capturing = 1;
inline constexpr char platform[] = "CPU", driver[] = "GPU runtime";
inline constexpr int release_major = 0, release_minor = 0;
inline constexpr std::uint64_t timer_resolution_ns = 0;
inline const char* message(status) { return "the bridge is built for the CPU alone"; }
inline std::uint64_t grid_extent(std::uint64_t dimension, std::uint64_t) { return dimension; }
inline bool capture_error(status) { return false; }
inline status take_runtime_error() { return ok; }
inline void unload(context, module) {}
#define TORCHLEAN_NO_GPU(NAME) \
  template <typename... T> status NAME(T&&...) { return 1; }
TORCHLEAN_NO_GPU(count) TORCHLEAN_NO_GPU(retain) TORCHLEAN_NO_GPU(set_current)
TORCHLEAN_NO_GPU(capability) TORCHLEAN_NO_GPU(architecture) TORCHLEAN_NO_GPU(grid_dimension)
TORCHLEAN_NO_GPU(driver_version) TORCHLEAN_NO_GPU(synchronize) TORCHLEAN_NO_GPU(memory)
TORCHLEAN_NO_GPU(load) TORCHLEAN_NO_GPU(find) TORCHLEAN_NO_GPU(block_limit)
TORCHLEAN_NO_GPU(launch) TORCHLEAN_NO_GPU(copy_from_host) TORCHLEAN_NO_GPU(copy)
TORCHLEAN_NO_GPU(copy_peer) TORCHLEAN_NO_GPU(fill) TORCHLEAN_NO_GPU(stream_synchronize)
TORCHLEAN_NO_GPU(create) TORCHLEAN_NO_GPU(destroy) TORCHLEAN_NO_GPU(begin_capture)
TORCHLEAN_NO_GPU(end_capture) TORCHLEAN_NO_GPU(capture_info) TORCHLEAN_NO_GPU(is_capturing)
TORCHLEAN_NO_GPU(nodes) TORCHLEAN_NO_GPU(instantiate) TORCHLEAN_NO_GPU(create_timed)
TORCHLEAN_NO_GPU(elapsed) TORCHLEAN_NO_GPU(record) TORCHLEAN_NO_GPU(wait)
TORCHLEAN_NO_GPU(event_synchronize)
#undef TORCHLEAN_NO_GPU

#else

using status = CUresult;
inline constexpr status ok = CUDA_SUCCESS;
using context = CUcontext;
using module = CUmodule;
using function = CUfunction;
using stream = CUstream;
using event = CUevent;
using graph = CUgraph;
using graph_exec = CUgraphExec;
using address = CUdeviceptr;
using capture_status = CUstreamCaptureStatus;
inline constexpr capture_status not_capturing = CU_STREAM_CAPTURE_STATUS_NONE;
inline constexpr capture_status capturing = CU_STREAM_CAPTURE_STATUS_ACTIVE;
inline constexpr char platform[] = "CUDA";
inline constexpr char driver[] = "CUDA driver";
// The resolution of an event timer's elapsed time, in nanoseconds: CUDA documents about 0.5
// microseconds for `cuEventElapsedTime`.
inline constexpr std::uint64_t timer_resolution_ns = 500;
inline constexpr int release_major = CUDA_VERSION / 1000;
inline constexpr int release_minor = CUDA_VERSION % 1000 / 10;

inline const char* message(status error) {
  const char* text = nullptr;
  cuGetErrorString(error, &text);
  return text;
}
// `cuInit`, called once. The driver stays initialized for the life of the process, and a failure is
// kept too: where no device is visible a call takes about 0.1 s, every time.
inline status initialize() {
  static const status result = cuInit(0);
  return result;
}
inline status count(int* devices) {
  const auto result = initialize();
  return result != CUDA_SUCCESS ? result : cuDeviceGetCount(devices);
}
// The driver handle of CUDA device `index`, with the driver initialized.
inline status device(CUdevice* result, std::int32_t index) {
  const auto initialized = initialize();
  return initialized != CUDA_SUCCESS ? initialized : cuDeviceGet(result, index);
}
// Retains the primary context of device `index`, the context of torch's CUDA work on it.
inline status retain(context* result, std::int32_t index) {
  CUdevice handle = 0;
  const auto found = device(&handle, index);
  return found != CUDA_SUCCESS ? found : cuDevicePrimaryCtxRetain(result, handle);
}
inline status set_current(context current) { return cuCtxSetCurrent(current); }
inline status attribute(int* value, CUdevice_attribute which, std::int32_t index) {
  CUdevice handle = 0;
  const auto found = device(&handle, index);
  return found != CUDA_SUCCESS ? found : cuDeviceGetAttribute(value, which, handle);
}
inline status capability(int* major, int* minor, std::int32_t index) {
  if (const auto result = attribute(major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, index);
      result != CUDA_SUCCESS)
    return result;
  return attribute(minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, index);
}
// The architecture NVRTC compiles for: `sm_` and the compute capability, such as `sm_80`.
inline status architecture(std::string* result, std::int32_t index) {
  int major = 0, minor = 0;
  const auto read = capability(&major, &minor, index);
  if (read == CUDA_SUCCESS) *result = "sm_" + std::to_string(major) + std::to_string(minor);
  return read;
}
// The largest grid extent of device `index` along x, in blocks.
inline status grid_dimension(std::uint64_t* blocks, std::int32_t index) {
  int extent = 0;
  const auto result = attribute(&extent, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, index);
  *blocks = static_cast<std::uint64_t>(extent);
  return result;
}
// The most blocks of `threads` threads a launch may have on a device whose grid dimension is
// `dimension`: the dimension itself.
inline std::uint64_t grid_extent(std::uint64_t dimension, std::uint64_t) { return dimension; }
// The driver's version, which a cached module's key names (`disk::key` in kernels.cpp).
inline status driver_version(int* version) {
  const auto initialized = initialize();
  return initialized != CUDA_SUCCESS ? initialized : cuDriverGetVersion(version);
}
inline status synchronize() { return cuCtxSynchronize(); }
inline status memory(std::size_t* free, std::size_t* total) { return cuMemGetInfo(free, total); }
// Unloads `loaded` once the work of `owner` is done, from any thread, though not during a stream
// capture on the calling thread, which the unload fails whatever `owner` is, or in `owner`, which
// the wait fails from whatever thread. If CUDA has already torn down the context, it has also
// reclaimed the module.
inline void unload(context owner, module loaded) {
  if (cuCtxPushCurrent(owner) != CUDA_SUCCESS) return;
  cuCtxSynchronize();
  cuModuleUnload(loaded);
  CUcontext previous = nullptr;
  cuCtxPopCurrent(&previous);
}
inline status load(module* result, const void* image) { return cuModuleLoadData(result, image); }
inline status find(function* result, module loaded, const char* name) {
  return cuModuleGetFunction(result, loaded, name);
}
inline status block_limit(int* threads, function kernel) {
  return cuFuncGetAttribute(threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel);
}
inline status launch(function kernel, unsigned blocks, unsigned threads, stream queue,
                     void** arguments) {
  return cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, queue, arguments, nullptr);
}
inline status copy_from_host(address target, const void* source, std::size_t bytes, stream queue) {
  return cuMemcpyHtoDAsync(target, source, bytes, queue);
}
inline status copy(address target, address source, std::size_t bytes, stream queue) {
  return cuMemcpyDtoDAsync(target, source, bytes, queue);
}
inline status copy_peer(address target, context target_context, address source,
                        context source_context, std::size_t bytes, stream queue) {
  return cuMemcpyPeerAsync(target, target_context, source, source_context, bytes, queue);
}
inline status fill(address target, unsigned char value, std::size_t bytes, stream queue) {
  return cuMemsetD8Async(target, value, bytes, queue);
}
inline status stream_synchronize(stream queue) { return cuStreamSynchronize(queue); }
inline status create(stream* result) { return cuStreamCreate(result, CU_STREAM_NON_BLOCKING); }
inline status destroy(stream queue) { return cuStreamDestroy(queue); }
inline status begin_capture(stream queue) {
  return cuStreamBeginCapture(queue, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
}
inline status end_capture(stream queue, graph* result) { return cuStreamEndCapture(queue, result); }
// CUDA 13's headers give `cuStreamGetCaptureInfo` the seven parameters of `_v3`; CUDA 12's give it
// the six of `_v2` and declare `_v3`, the same driver call, by name from 12.3 on.
inline status capture_info(stream queue, capture_status* state, std::uint64_t* id) {
  cuuint64_t value = 0;
#if CUDA_VERSION >= 13000
  const auto result =
      cuStreamGetCaptureInfo(queue, state, &value, nullptr, nullptr, nullptr, nullptr);
#else
  const auto result =
      cuStreamGetCaptureInfo_v3(queue, state, &value, nullptr, nullptr, nullptr, nullptr);
#endif
  *id = value;
  return result;
}
inline status is_capturing(stream queue, capture_status* state) {
  return cuStreamIsCapturing(queue, state);
}
inline status nodes(graph captured, std::size_t* count) {
  return cuGraphGetNodes(captured, nullptr, count);
}
inline status instantiate(graph_exec* result, graph captured) {
  return cuGraphInstantiateWithFlags(
      result, captured,
      CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH |
          CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY);
}
inline status destroy(graph captured) { return cuGraphDestroy(captured); }
inline status destroy(graph_exec exec) { return cuGraphExecDestroy(exec); }
inline status launch(graph_exec exec, stream queue) { return cuGraphLaunch(exec, queue); }
inline status create(event* result) { return cuEventCreate(result, CU_EVENT_DISABLE_TIMING); }
inline status create_timed(event* result) { return cuEventCreate(result, CU_EVENT_DEFAULT); }
// CUDA 13's headers map `cuEventElapsedTime` to `_v2`, the same driver call under a new name.
inline status elapsed(float* ms, event from, event to) { return cuEventElapsedTime(ms, from, to); }
inline status destroy(event done) { return cuEventDestroy(done); }
inline status record(event done, stream queue) { return cuEventRecord(done, queue); }
inline status wait(stream queue, event done) { return cuStreamWaitEvent(queue, done, 0); }
inline status event_synchronize(event done) { return cuEventSynchronize(done); }

// Errors of an operation that a stream capture does not allow, or of memory for the graph. The
// CUDA runtime's error codes are the driver's.
inline bool capture_error(status error) {
  switch (error) {
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED:
    case CUDA_ERROR_STREAM_CAPTURE_MERGE:
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED:
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED:
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION:
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD:
    case CUDA_ERROR_CAPTURED_EVENT:
    case CUDA_ERROR_OUT_OF_MEMORY:
      return true;
    default:
      return false;
  }
}

// The last error of the CUDA runtime on this thread, which reading clears. Torch's own calls of
// the runtime leave their errors there, and torch's check after its next kernel launch would
// report one left behind. The bridge does not link the runtime, so this finds `cudaGetLastError`
// in the runtime that torch's CUDA library is linked with: the lookup goes through the
// dependencies of `libc10_cuda.so`, which is loaded, since the bridge imports from it. Without it
// there is no such error.
inline status take_runtime_error() {
  using Reader = int (*)();
  static const auto reader = [] {
    void* torch_cuda = dlopen("libc10_cuda.so", RTLD_NOLOAD | RTLD_LAZY);
    return reinterpret_cast<Reader>(torch_cuda ? dlsym(torch_cuda, "cudaGetLastError") : nullptr);
  }();
  return reader ? static_cast<CUresult>(reader()) : CUDA_SUCCESS;
}

#endif

}  // namespace gpu
}  // namespace torchlean
