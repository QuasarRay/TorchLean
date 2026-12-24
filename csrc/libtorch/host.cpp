// Generated kernels on the CPU (`host.h`).
#include "host.h"
#include "binary.h"
#include "torchlean_libtorch.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

extern char** environ;

namespace torchlean::host {
namespace {

// The options of every compilation: no contraction of a product and a sum, only the two licenses
// that change no value, no `errno` and no floating-point traps, and memory that kernels may read
// and write at another type, as a pair of words.
constexpr const char* options[] = {
    "-x", "c++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-fno-math-errno",
    "-fno-trapping-math", "-fno-strict-aliasing", "-fopenmp-simd",
    "-fvisibility=hidden", "-fPIC", "-shared", "-w"};

std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}

// The files of one compilation, in a directory of its own.
struct Workspace {
  std::string path;
  Workspace() {
    const char* root = std::getenv("TMPDIR");
    path = std::string(root && *root ? root : "/tmp") + "/torchlean-kernel-XXXXXX";
    TORCHLEAN_CHECK(::mkdtemp(path.data()), "kernel: no temporary directory at ", path);
  }
  ~Workspace() {
    for (const char* name : {"/kernel.cpp", "/torchlean_binary.cuh", "/kernel.so", "/log"})
      ::unlink((path + name).c_str());
    ::rmdir(path.c_str());
  }
};

// The times `word` occurs in `text`.
std::size_t occurrences(std::string_view text, std::string_view word) {
  std::size_t count = 0;
  for (auto at = text.find(word); at != text.npos; at = text.find(word, at + 1)) ++count;
  return count;
}

// This thread's stacks for the fibers of a block, whose pages are used as the fibers touch them.
char* stacks() {
  constexpr std::size_t bytes = lane_limit * stack_bytes;
  struct Stacks {
    void* base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    ~Stacks() { if (base != MAP_FAILED) ::munmap(base, bytes); }
  };
  thread_local const Stacks held;
  TORCHLEAN_CHECK(held.base != MAP_FAILED, "kernel: no memory for the stacks of a block");
  return static_cast<char*>(held.base);
}

}  // namespace

const std::string& identity() {
  static const std::string text = [] {
    std::string result = TORCHLEAN_CXX;
    for (const char* option : options) result += std::string(" ") + option;
    std::ifstream cpu("/proc/cpuinfo");
    for (std::string line; std::getline(cpu, line);)
      if (line.rfind("flags", 0) == 0 || line.rfind("Features", 0) == 0) {
        result += "\n" + line;
        break;
      }
    return result + "\n" + kernel_header + kernel_footer + binary_cuda;
  }();
  return text;
}

std::string compile(const std::string& source) {
  const Workspace work;
  const bool names_waits = source.find("__syncthreads") != std::string::npos ||
                           source.find("__shfl_xor_sync") != std::string::npos;
  // Whether the kernel reads its indices only as the number of its thread in the launch.
  const auto numbers = occurrences(source, "blockIdx.x * blockDim.x + threadIdx.x");
  const bool any_width = occurrences(source, "blockIdx") == numbers &&
                         occurrences(source, "blockDim") == numbers &&
                         occurrences(source, "threadIdx") == numbers;
  // The kernel's indices, which the device language has as variables, are its first parameters.
  constexpr std::string_view name = "torchlean_kernel(";
  const auto at = source.find(name);
  TORCHLEAN_CHECK(at != std::string::npos, "kernel: the source defines no torchlean_kernel");
  std::ofstream(work.path + "/torchlean_binary.cuh", std::ios::binary) << binary_cuda;
  const std::string input = work.path + "/kernel.cpp", output = work.path + "/kernel.so",
                    log = work.path + "/log";
  // `TORCHLEAN_CXX` is the compiler's path and its version.
  const std::string known = TORCHLEAN_CXX, compiler = known.substr(0, known.rfind(' '));
  // Compiles the kernel, its threads as fibers or as the iterations of a loop.
  const auto compiled = [&](bool fibers) {
    std::ofstream(input, std::ios::binary)
        << (fibers ? "#define TL_FIBERS\n" : "") << "#define TL_STACK_BYTES " << stack_bytes
        << (any_width && !fibers ? "\n#define TL_ANY_WIDTH 1\n" : "\n")
        << kernel_header << source.substr(0, at + name.size())
        << "const uint3 blockIdx, const uint3 threadIdx, const uint3 blockDim, "
        << source.substr(at + name.size()) << kernel_footer;
    std::vector<const char*> arguments{compiler.c_str()};
    arguments.insert(arguments.end(), std::begin(options), std::end(options));
    for (const char* argument : {"-o", output.c_str(), input.c_str(), "-lm"})
      arguments.push_back(argument);
    arguments.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    ::posix_spawn_file_actions_init(&actions);
    ::posix_spawn_file_actions_addopen(&actions, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC,
                                       0600);
    ::posix_spawn_file_actions_adddup2(&actions, 1, 2);
    pid_t child = 0;
    const int spawned = ::posix_spawn(&child, compiler.c_str(), &actions, nullptr,
                                      const_cast<char* const*>(arguments.data()), environ);
    ::posix_spawn_file_actions_destroy(&actions);
    TORCHLEAN_CHECK(spawned == 0, "kernel: the C++ compiler ", compiler, " does not run");
    int status = 0;
    while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
    return status == 0;
  };
  // A kernel whose text names a wait may have it only in a function it does not call: the loop,
  // in which a wait is an error, compiles then.
  TORCHLEAN_CHECK(compiled(false) || (names_waits && compiled(true)), "kernel compilation by ",
                  compiler, " failed:\n", read_file(log));
  return read_file(output);
}

Library::Library(const std::string& image) {
  // The loader knows a library by its path, so each has a file of its own while it loads.
  const Workspace work;
  const std::string path = work.path + "/kernel.so";
  std::ofstream(path, std::ios::binary) << image;
  handle_ = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  TORCHLEAN_CHECK(handle_, "kernel: the dynamic loader refuses its library: ", ::dlerror());
  run_ = reinterpret_cast<decltype(run_)>(::dlsym(handle_, "torchlean_launch"));
  any_width_ = *static_cast<const bool*>(::dlsym(handle_, "torchlean_any_width"));
}

Library::~Library() { ::dlclose(handle_); }

void Library::launch(std::uint64_t count, unsigned lanes,
                     const std::vector<std::uint64_t>& words) const {
  std::uint32_t threads = 1;
  check(torch_get_num_threads(&threads));
  if (any_width_)
    lanes = static_cast<unsigned>(std::clamp<std::uint64_t>(count / (4 * threads), 1, lanes));
  const std::uint64_t blocks = (count + lanes - 1) / lanes;
  // The calling thread runs the first blocks, twice as many each time, until a run takes 10
  // microseconds; the last run's time gives the number of blocks that take 50, a thread's task.
  std::uint64_t done = 0, run = 1;
  std::chrono::duration<double, std::micro> spent{};
  for (; done < blocks && spent.count() < 10; done += run, run *= 2) {
    run = std::min(run, blocks - done);
    const auto start = std::chrono::steady_clock::now();
    run_(words.data(), static_cast<unsigned>(done), static_cast<unsigned>(done + run), lanes,
         stacks());
    spent = std::chrono::steady_clock::now() - start;
  }
  if (done == blocks) return;
  const auto grain = static_cast<std::int64_t>(1 + 50 * (run / 2) / spent.count());
  const auto body = [&](std::int64_t first, std::int64_t last) {
    run_(words.data(), static_cast<unsigned>(first), static_cast<unsigned>(last), lanes, stacks());
  };
  check(torch_parallel_for(
      static_cast<std::int64_t>(done), static_cast<std::int64_t>(blocks), grain,
      [](std::int64_t first, std::int64_t last, void* run) {
        (*static_cast<const decltype(body)*>(run))(first, last);
      },
      const_cast<void*>(static_cast<const void*>(&body))));
}

}  // namespace torchlean::host
