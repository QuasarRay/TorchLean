#pragma once

// The runtime compiler of generated kernels, one for each GPU runtime of `gpu.h`: NVRTC
// (`nvrtc.cpp`) for CUDA and hipRTC (`hiprtc.cpp`) for ROCm; CMake builds the one of the bridge's
// runtime. Either compiles with no contraction of a product and a sum into a fused operation, with
// subnormals kept and with correctly rounded division, and gives the kernel the bundled header
// `torchlean_binary.cuh` (`binary.h`).
#include <string>

namespace torchlean __attribute__((visibility("hidden"))) {
namespace compiler {

#if defined(TORCHLEAN_CPU)
// A build for the CPU alone has no runtime compiler: `host.h` compiles its kernels.
inline std::string compile(const std::string&, const std::string&) { return {}; }
inline const std::string& identity() {
  static const std::string none;
  return none;
}
#else

// The machine code of the kernel `source`, a translation unit defining `torchlean_kernel`, for the
// device architecture `architecture` (`gpu::architecture`). A failed compilation throws, with the
// compiler's log.
std::string compile(const std::string& source, const std::string& architecture);

// What besides the source and the architecture fixes the machine code `compile` gives: the
// compiler's name and version, the options it passes and the text of the bundled header. The disk
// cache of machine code (`kernels.cpp`) keys every entry by it, so a new compiler, option or header
// misses every entry made before.
const std::string& identity();
#endif

}  // namespace compiler
}  // namespace torchlean
