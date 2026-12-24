// Lean-LibTorch interface: elementwise operations and tensor operators, with their explicit
// backward calls. Buffers are in `buffer.cpp`, the runtime controls in `controls.cpp`, generated
// kernels in `kernels.cpp`, matrix products in `matmul.cpp` and the class-axis losses in
// `losses.cpp`.
#include "torchlean_libtorch.h"
#include "exact.h"
#include "pointwise_kernels.h"
#include "replay.h"
#include "unstable.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace torchlean {

// Algebraic.divNat on the device: each entry of `x` divided once by its exact count, `counts` an
// integer tensor that broadcasts to the shape of `x`, every count at most `bound`. The counts are
// read in binary64, exact below 2^53, so no count is rounded in the dtype of `x` first. ATen turns
// a CPU scalar divisor into a product with its rounded reciprocal, which changes bits: binary32
// 147 * 2^-149 / 98 rounds to 2^-148, the product to 2^-149; the divisor here is a device tensor.
// binary64 divides once. binary32 divides in binary64 and then rounds to binary32; for finite s
// and 1 <= n < 2^29, RN32(RN64(s / n)) = RN32(s / n). Since |s| >= |s / n|, s is a multiple of the
// binary32 spacing D at s / n and n * M of D / 2 for a binary32 midpoint M, so a quotient other than
// M lies at least D / (2n) > D * 2^-30 from M, more than binary64's half spacing there: the
// binary64 rounding cannot reach or cross M, and a midpoint quotient is exact in binary64 and takes
// binary32's tie rule. Subnormal quotients have D = 2^-149, and a nonzero quotient exceeds 2^-178,
// a normal binary64 number. Zeros keep their sign; infinities and NaNs pass both roundings; the
// count zero is the IEEE division by zero.
Tensor divide_by_counts(const Tensor& x, const Tensor& counts, uint64_t bound) {
  const auto dtype = x.scalar_type();
  const auto n = aten<"to.dtype">(counts, kDouble);
  if (dtype == kDouble) {
    require(bound < (uint64_t{1} << 53), "divCount: a binary64 count must be below 2^53");
    return aten<"div.Tensor">(x, n);
  }
  if (dtype == kHalf || dtype == kBFloat16) {
    // Algebraic.divNat of binary16 and bfloat16: the exact quotient rounded once to the format. The
    // binary32 quotient r = RN32(s / n) is made round-to-odd: where the binary64 residual s - r n
    // is finite and nonzero and r has an even last bit, r moves one binary32 unit toward s / n.
    // The residual is exact: r n has at most 53 bits and is within a factor 2 of s (Sterbenz), or
    // both are multiples of 2^-149. With 24 >= p + 2 bits, rounding a round-to-odd value to the
    // format is the single rounding of s / n (Boldo and Melquiond), at every count below 2^29;
    // RN16(RN32(s / n)) alone rounds twice from 2^13 + 3 (binary16) and 65791 (bfloat16).
    require(bound < (uint64_t{1} << 29), "divCount: a 16-bit count must be below 2^29");
    const auto wide = aten<"to.dtype">(x, kDouble);
    const auto r = aten<"to.dtype">(aten<"div.Tensor">(wide, n), kFloat);
    const auto residual = sub(wide, aten<"mul.Tensor">(aten<"to.dtype">(r, kDouble), n));
    const auto inexact = aten<"logical_and">(
        aten<"isfinite">(residual),
        aten<"ne.Tensor">(residual, scalar_for(residual, std::int64_t{0})));
    const auto word = aten<"view.dtype">(r, kInt);
    const auto even = aten<"eq.Tensor">(
        aten<"bitwise_and.Tensor">(word, scalar_for(word, std::int64_t{1})),
        scalar_for(word, std::int64_t{0}));
    const double infinity = std::numeric_limits<double>::infinity();
    const auto toward = where(
        aten<"gt.Tensor">(residual, scalar_for(residual, std::int64_t{0})),
        scalar_tensor(infinity, torchlean::options(r)),
        scalar_tensor(-infinity, torchlean::options(r)));
    return aten<"to.dtype">(
        where(aten<"logical_and">(inexact, even), aten<"nextafter">(r, toward), r),
        dtype);
  }
  require(dtype == kFloat, "divCount: a floating-point buffer is required");
  require(bound < (uint64_t{1} << 29), "divCount: a binary32 count must be below 2^29");
  return aten<"to.dtype">(aten<"div.Tensor">(aten<"to.dtype">(x, kDouble), n), kFloat);
}

// `divide_by_counts` with the one count `count` for every entry: where the dtype is binary32 or
// binary64 and holds the count exactly, one IEEE division an entry in one kernel (`quotientOf` in
// TorchLean/CUDA/LibTorch/Pointwise.lean).
Tensor divide_by_count(const Tensor& x, uint64_t count) {
  const auto dtype = x.scalar_type();
  if ((dtype == kFloat && count <= (uint64_t{1} << 24)) ||
      (dtype == kDouble && count < (uint64_t{1} << 53)))
    return run_pointwise(pointwise::quotient, {x},
                         {constant_word(static_cast<double>(count), dtype)});
  return divide_by_counts(
      x, scalar_tensor(static_cast<double>(count), torchlean::options(x).dtype(kDouble)), count);
}

// The bound `divide_by_counts` checks for `counts`, of which `bound` is an upper bound known on the
// host: `bound` itself where the division of `dtype` is proved for it (binary64, or below 2^29),
// else the largest count, read from the device, so that counts that stay small pass whatever the
// host bound, and `0` for no counts. That read is refused inside a replay region first, since a
// replay records no read.
uint64_t count_bound(const Tensor& counts, uint64_t bound, ScalarType dtype, const char* what) {
  if (bound < (uint64_t{1} << 29) || dtype == kDouble) return bound;
  if (counts.numel() == 0) return 0;  // no fiber: no count to divide by
  if (replay::region) replay::unreplayable(what);
  return static_cast<uint64_t>(item<std::int64_t>(
      aten<"amax">(torchlean::reshape(counts, {counts.numel()}), {0}, false)));
}

// Native buffers are real: an ordered magnitude bound rejects both infinities and NaNs.
Tensor finite(const Tensor& x) {
  return aten<"lt.Tensor">(aten<"abs">(x), scalar_for(x, std::numeric_limits<double>::infinity()));
}

// A new row-major tensor with the entries of the view `view`, in one copy: `clone` keeps the
// strides of a dense view, which `box` would then copy again into row-major order.
Tensor fresh(const Tensor& view) {
  return view.is_contiguous() ? aten<"clone">(view) : aten<"contiguous">(view);
}

// The device scalars of `dtype`: its storage type `S`, the type `C` ATen computes it in (binary32
// for binary16 and bfloat16, its opmath type), `load` and `store` between them, `R`, which rounds a
// `C` result to the dtype as ATen rounds the result of each operation, `count_quotient`,
// `divide_by_count`'s exact quotient rounded once, and `A`, the type a kernel's row sums accumulate
// in before each is rounded to the dtype: binary64 for binary32 and binary64, binary32 (`C`) for
// the 16-bit dtypes. A host constant arrives as a value of the dtype (`rounded`), which `C` holds.
std::string kernel_scalars(ScalarType dtype) {
  // Binary64 and binary32 compute in their own type; the quotient of binary32 is the binary64
  // quotient rounded once, and of binary64 the binary64 quotient itself.
  if (dtype == kDouble || dtype == kFloat) {
    return std::string("typedef ") + (dtype == kDouble ? "double" : "float") + R"CUDA( S;
typedef S C;
typedef double A;
__device__ __forceinline__ C load(S x) { return x; }
__device__ __forceinline__ S store(C x) { return x; }
__device__ __forceinline__ C R(C x) { return x; }
__device__ __forceinline__ C count_quotient(C s, double n) { return (C)((double)s / n); }
)CUDA";
  }
  // Round to nearest, ties to even, from binary32; a NaN stays a quiet NaN with its sign.
  const std::string conversions = dtype == kHalf ? R"CUDA(
__device__ __forceinline__ unsigned short to16(float f) {
  const unsigned int x = __float_as_uint(f), sign = (x >> 16) & 0x8000u, a = x & 0x7fffffffu;
  if (a > 0x7f800000u) return (unsigned short)(sign | 0x7e00u | ((a >> 13) & 0x3ffu));
  if (a >= 0x477ff000u) return (unsigned short)(sign | 0x7c00u);
  if (a < 0x38800000u)
    return (unsigned short)(sign | (unsigned int)rintf(__uint_as_float(a) * 16777216.0f));
  const unsigned int r = a + 0xfffu + ((a >> 13) & 1u) - 0x38000000u;
  return (unsigned short)(sign | (r >> 13));
}
__device__ __forceinline__ float from16(unsigned short h) {
  const unsigned int sign = ((unsigned int)h & 0x8000u) << 16, e = (h >> 10) & 0x1fu,
                     m = h & 0x3ffu;
  if (e == 0) {
    const float v = (float)m * 5.9604644775390625e-8f;
    return sign ? -v : v;
  }
  if (e == 31) return __uint_as_float(sign | 0x7f800000u | (m << 13));
  return __uint_as_float(sign | ((e + 112u) << 23) | (m << 13));
}
)CUDA"
                                                   : R"CUDA(
__device__ __forceinline__ unsigned short to16(float f) {
  const unsigned int x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((x >> 16) | 0x40u);
  return (unsigned short)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float from16(unsigned short h) {
  return __uint_as_float((unsigned int)h << 16);
}
)CUDA";
  return conversions + R"CUDA(
typedef unsigned short S;
typedef float C;
typedef float A;
__device__ __forceinline__ C load(S x) { return from16(x); }
__device__ __forceinline__ S store(C x) { return to16(x); }
__device__ __forceinline__ C R(C x) { return from16(to16(x)); }
__device__ __forceinline__ C count_quotient(C s, double n) {
  const double wide = (double)s;
  float r = (float)(wide / n);
  const double residual = wide - (double)r * n;
  if (isfinite(residual) && residual != 0.0 && (__float_as_uint(r) & 1u) == 0u)
    r = nextafterf(r, residual > 0.0 ? __int_as_float(0x7f800000) : __int_as_float(0xff800000));
  return R(r);
}
)CUDA";
}

std::string math_source(std::string_view name, size_t arity, ScalarType dtype) {
  std::string parameters, arguments;
  for (size_t i = 0; i < arity; ++i) {
    const auto x = "x" + std::to_string(i);
    parameters += "const S* " + x + ", ";
    arguments += (i == 0 ? "load(" : ", load(") + x + "[i])";
  }
  return kernel_scalars(dtype) + "extern \"C\" __global__ void torchlean_kernel(" + parameters +
         "S* y, unsigned long long count) {\n"
         "  const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;"
         "\n  if (i < count) y[i] = store(" + std::string(name) + (dtype == kDouble ? "" : "f") +
         "(" + arguments + "));\n}\n";
}

Tensor run_math(const KernelText& source, const std::vector<Tensor>& inputs) {
  std::vector<Tensor> tensors;
  std::vector<uint64_t> arguments;
  for (const auto& input : inputs) {
    require(input.numel() == inputs.front().numel() &&
                input.scalar_type() == inputs.front().scalar_type(),
            "LibTorch math function: operands of one size and dtype expected");
    tensors.push_back(readable(input));
    arguments.push_back(address(tensors.back()));
  }
  const auto result = aten<"empty_like">(tensors.front());
  const auto n = static_cast<uint64_t>(result.numel());
  if (n == 0) return result;
  tensors.push_back(result);
  arguments.insert(arguments.end(), {address(result), n});
  std::vector<launch> launches{{n, std::move(arguments)}};
  enqueue_rows(source, launches, tensors);
  return result;
}

}  // namespace torchlean

// Elementwise operations

namespace torchlean::elementwise {

namespace {

using torchlean::box;
using torchlean::divide_by_count;
using torchlean::invoke;
using torchlean::product;
using torchlean::require;
using torchlean::tensor;

Tensor flat(b_lean_obj_arg object) {
  return torchlean::reshape(tensor(object), {-1});
}

void same_size(const Tensor& a, const Tensor& b, const char* message) {
  require(a.numel() == b.numel(), message);
  require(a.scalar_type() == b.scalar_type(), "LibTorch buffer operation: dtype mismatch");
}

// The kernel of the pointwise formula `formula` (`TorchLean.LibTorch.Pointwise`) on `inputs` with
// the constants `values` rounded to the inputs' dtype: one launch in every dtype.
Tensor formula_of(const pointwise::Formula& formula, std::vector<Tensor> inputs,
                  std::initializer_list<double> values = {}) {
  const auto dtype = inputs.front().scalar_type();
  std::vector<uint64_t> words;
  for (const double value : values) words.push_back(constant_word(rounded(value, dtype), dtype));
  return run_pointwise(formula, std::move(inputs), words);
}

// Ordered comparison preserves NaN and selects positive zero for both signed zeros.
Tensor selected_sqrt(const Tensor& x) { return formula_of(pointwise::sqrt_clamp_negative, {x}); }

// Match Activation.relu's ordered maximum: preserve NaN, but normalize both zeros to +0.
Tensor selected_relu(const Tensor& x) { return formula_of(pointwise::relu, {x}); }

// a + b c with c rounded to the dtype, as fma(b, c, a): one rounding. CUDA addcmul evaluates this
// std::fma when its value is exactly one (DeviceAddCmulCdiv.cuh), but that value is a Scalar, which
// the stable dispatcher does not pass, and add with alpha fuses only if the SDK's compiler
// contracted it, so the generated kernel of `TorchLean.LibTorch.Pointwise.axpyOf` calls the fma.
// TorchLeanTest.CUDA.Numerics checks it.
// With c first rounded to the dtype, binary32 and binary64 results are rounded once. binary16 and
// bfloat16 operands are computed in binary32, where they and c are exact, and the fused result,
// rounded to binary32, is then rounded to the dtype, as ATen's addcmul rounds through its binary32
// opmath type; that can differ from one rounding in the last place. The launch does not wait, so
// a replay region captures it.
Tensor axpy(const Tensor& a, const Tensor& b, double c) {
  const auto dtype = a.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype) && b.scalar_type() == dtype && b.numel() == a.numel(),
                  "axpy: operands of one size and real dtype expected");
  return formula_of(pointwise::axpy, {a, b}, {c});
}

void require_weight(double weight) {
  require(std::isfinite(weight) && weight > 0.0 && weight <= 1.0,
          "LibTorch running mean: weight must be finite and in (0, 1]");
}

// The constants of the running mean's kernel at `weight`, a value of `dtype`: `1 - weight`
// rounded to the dtype, then `weight` (`TorchLean.LibTorch.Pointwise.meanUpdate`).
std::vector<uint64_t> mean_constants(double weight, ScalarType dtype) {
  return {constant_word(rounded(1.0 - weight, dtype), dtype), constant_word(weight, dtype)};
}

// `Buffer.meanUpdate`: one launch of the kernel of `TorchLean.LibTorch.Pointwise.meanUpdate`.
Tensor mean_update(const Tensor& mean, const Tensor& sample, double weight) {
  require_weight(weight);
  return run_pointwise(pointwise::mean_update, {mean, sample},
                       mean_constants(weight, mean.scalar_type()));
}

// The constants of `Activation.geluTanh`: `0.044715`, rounded to the dtype by `rounded`
// (binary32 0x3d372713, binary64 the value nearest 0.044715), and `sqrt(2 / pi)` computed in the
// dtype, the square root of the rounded quotient of 2 by the rounded pi: binary32 0x3f4c4229, one
// unit in the last place below PyTorch's kBeta rounded to binary32; binary64 the value nearest.
constexpr double kGeluKappa = 0.044715;

double gelu_beta(ScalarType dtype) {
  if (dtype == kDouble) return std::sqrt(2.0 / M_PI);
  const auto quotient = static_cast<float>(2.0 / rounded(M_PI, dtype));
  return rounded(std::sqrt(static_cast<float>(rounded(quotient, dtype))), dtype);
}

// The slope of sigmoid, or of tanh with `TL_TANH` 1, at `x` times `g` for one scalar `T`, each
// operation rounded once in the dtype. Where the slope or its product lost range, the product is
// repaired. In binary32 (`TL_WIDE` 1) the repair replays TorchLean.Numeric.sigmoidTanhSlope,
// q^2 g / (1 + q^2)^2 or 4 q^4 g / (1 + q^4)^2, in binary64, rounded once to binary32: its binary64
// error, below 8 units of 2^-53 relative, decides that rounding only next to a midpoint, and a
// binary32 q below the least normal sends the rule to its enclosure of the exact slope, for which
// the binary64 exp stands in. In binary64, which has no wider device type, and in the 16-bit dtypes
// it shares the incoming magnitude between the exponential factors before squaring, so the weighted
// gradient fits where a rounded slope is zero. The programs of `TorchLean.LibTorch.Pointwise`, of
// one format each, do not express the binary64 replay.
constexpr char activation_kernel[] = R"CUDA(
#if TL_WIDE
#define TL_EXP expf
#define TL_ABS fabsf
#define TL_INF __int_as_float(0x7f800000)
#else
#define TL_EXP exp
#define TL_ABS fabs
#define TL_INF __longlong_as_double(0x7ff0000000000000LL)
#endif

__device__ inline T slope(T x, T g) {
  const T magnitude = TL_ABS(x);
  const T z = TL_EXP(-magnitude);
  const T denominator = (TL_TANH ? z * z : z) + (T)1;
  T local;
  if (TL_TANH) {
    const T reciprocalCosh = (z + z) / denominator;
    local = reciprocalCosh * reciprocalCosh;
  } else {
    local = z / (denominator * denominator);
  }
  const T ordinary = local * g;
  const T halfArgument = magnitude * (T)-0.5;
  const T q = TL_EXP(halfArgument);
  const T gradientMagnitude = TL_ABS(g);
  const T least = TL_LEAST;
#if TL_WIDE
  const double wideQ = q < least ? exp((double)magnitude * -0.5) : (double)q;
  double power = wideQ * wideQ;
  if (TL_TANH) power = power * power;
  const double wideDenominator = power + 1.0;
  double weighted = (power * (double)g) / (wideDenominator * wideDenominator);
  if (TL_TANH) {
    weighted = weighted * 4.0;
  } else if (magnitude > (T)0 && halfArgument > -least) {
    // At a nonzero x whose half argument rounds below the least normal, the rule encloses the
    // exact slope, which lies below the replay's 1/4 by a relative x^2/4 < 2^-250. One binary64
    // step toward zero rounds as the exact value does: both lie below g/4 and above every
    // binary32 number or midpoint below it. weighted * 0 keeps the sign of a zero.
    weighted = nextafter(weighted, weighted * 0.0);
  }
  const T repaired = (T)weighted;
#else
  T amplitude = (T)sqrt(gradientMagnitude) * q;
  if (TL_TANH) amplitude = (amplitude * q) * (T)2;
  amplitude = amplitude / denominator;
  const T repaired = copysign(amplitude * amplitude, g);
#endif
  const bool lostRange = TL_ABS(local) < least || TL_ABS(ordinary) < least;
  const bool repair = lostRange && TL_ABS(x) < TL_INF && gradientMagnitude < TL_INF;
  return repair ? repaired : ordinary;
}

extern "C" __global__ void torchlean_kernel(const T* x, const T* g, T* out,
                                            unsigned long long n) {
  const unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index < n) out[index] = slope(x[index], g[index]);
}
)CUDA";

// The slope of sigmoid or tanh at `x` times `g`, two tensors of one dtype and size, in one launch of
// `activation_kernel`, which does not wait, so a replay region captures it.
Tensor activation_backward(const Tensor& x, const Tensor& g, bool is_tanh) {
  const auto dtype = x.scalar_type();
  const size_t format = dtype == kFloat ? 0 : dtype == kDouble ? 1 : dtype == kHalf ? 2 : 3;
  const auto& source = kernel_text_of<8>(2 * format + is_tanh, [&] {
    char least[32];
    std::snprintf(least, sizeof least, "%a", torchlean::min_normal(dtype));
    const std::string text =
        std::string("typedef ") + (dtype == kDouble ? "double" : "float") + " T;\n#define TL_WIDE " +
        (dtype == kFloat ? "1" : "0") + "\n#define TL_TANH " + (is_tanh ? "1" : "0") +
        "\n#define TL_LEAST ((T)" + least + ")\n" + activation_kernel;
    return sixteen_bit(dtype) ? exact::sixteen_source(dtype, text) : text;
  });
  const auto input = aten<"contiguous">(x);
  const auto upstream = aten<"contiguous">(g);
  const auto result = aten<"empty_like">(input);
  const auto n = static_cast<uint64_t>(input.numel());
  if (n == 0) return result;
  std::vector<launch> launches{{n, {address(input), address(upstream),
                                    reinterpret_cast<uint64_t>(result.mutable_data_ptr()), n}}};
  enqueue_rows(source, launches, {input, upstream, result});
  return result;
}

// SiLU, GELU and their slopes take their formulas at every input, as the Lean definitions do:
// at an infinity a formula that computes `inf * 0` gives that NaN.
// Each is one launch of the kernel of its formula (`TorchLean.LibTorch.Pointwise.siluOf` and the
// others), one rounded stage per operation.
Tensor staged_silu(const Tensor& x) { return formula_of(pointwise::silu, {x}); }

Tensor staged_silu_backward(const Tensor& x, const Tensor& g) {
  return formula_of(pointwise::silu_bwd, {x, g});
}

// The constants of the GELU formulas (`TorchLean.LibTorch.Pointwise.geluOf` and
// `geluBackwardOf`) in `dtype`: kappa and beta, and for the pullback 3 kappa rounded from the
// rounded kappa.
std::vector<uint64_t> gelu_constants(ScalarType dtype, bool pullback) {
  const double beta = gelu_beta(dtype);
  const double kappa = rounded(kGeluKappa, dtype);
  std::vector<uint64_t> words{constant_word(kappa, dtype), constant_word(beta, dtype)};
  if (pullback) words.push_back(constant_word(rounded(3.0 * kappa, dtype), dtype));
  return words;
}

// `Activation.geluTanh` in its order, `(0.5 x) (1 + tanh (beta (x + kappa x^3)))`, each operation
// rounded once in the dtype, in one launch; the device's `tanh` is its own approximation.
Tensor staged_gelu(const Tensor& x) {
  return run_pointwise(pointwise::gelu, {x}, gelu_constants(x.scalar_type(), false));
}

Tensor staged_gelu_backward(const Tensor& x, const Tensor& g) {
  return run_pointwise(pointwise::gelu_bwd, {x, g}, gelu_constants(x.scalar_type(), true));
}

// IEEE 754-2019 9.6 `maximum` and `minimum`: a NaN where an operand is one, and at equal zeros the
// larger zero, `+0` unless both are `-0`, and the smaller, `-0` unless both are `+0`.
Tensor buffer_maximum(const Tensor& a, const Tensor& b) {
  return formula_of(pointwise::max, {a, b});
}

Tensor buffer_minimum(const Tensor& a, const Tensor& b) {
  return formula_of(pointwise::min, {a, b});
}

// Context.fmax and fmin at Float32 and Float: IEEE 754-2019 9.6 maximumNumber and minimumNumber,
// the number against a NaN, except that where both are NaNs the result is `a` unchanged, a
// signaling NaN included, since the quietNaN of those scalars is the identity. Not aten's fmax and
// fmin, which on CPU tensors return the first of two zeros.
Tensor number_maximum(const Tensor& a, const Tensor& b) {
  return formula_of(pointwise::fmax, {a, b});
}

Tensor number_minimum(const Tensor& a, const Tensor& b) {
  return formula_of(pointwise::fmin, {a, b});
}

// The gradients of the first (bit 0 of `need`) and second (bit 1) operand; an unrequested one is
// an empty buffer.
lean_obj_res minmax_backward(const Tensor& a, const Tensor& b, const Tensor& g, bool maximum,
                             uint32_t need) {
  // The CPU rule, by selection: the strict winner receives g bit for bit, the strict loser +0 at
  // every g, and a tie or an unordered pair (a NaN operand) half of g each. The share of `a` wins
  // where it is the larger for `maximum` and the smaller otherwise, and the share of `b` the other
  // way round.
  const auto& first = maximum ? pointwise::larger_share : pointwise::smaller_share;
  const auto& second = maximum ? pointwise::smaller_share : pointwise::larger_share;
  auto da = (need & 1u) ? formula_of(first, {a, b, g}) : no_entries(g);
  auto db = (need & 2u) ? formula_of(second, {a, b, g}) : no_entries(g);
  return product(std::move(da), std::move(db));
}

// The deterministic flat sum, `LibTorch.reduceSumTree`: the order `ReduceOrder.cudaTree`, the grid of
// 256 lanes a block and at most 65535 blocks a pass (`exact::grid`); a single
// value also takes one pass, and no values sum to `+0`. A different reduction tree can change finite
// results even when it is itself deterministic.
Tensor deterministic_sum(const Tensor& input) {
  const auto n = static_cast<uint64_t>(input.numel());
  return exact::grid(torchlean::reshape(input, {-1}), 1, n, 1, 8, 65535);
}

Tensor reduce_sum(const Tensor& x) {
  if (unstable::deterministic()) {
    return deterministic_sum(x);
  }
  return torchlean::reshape(aten<"sum">(x), {1});
}

// Tensor.mseLoss at .mean of the differences d: the sum of the squares divided once by the
// count n, or, where that sum overflows while every difference is finite, the sum of d * (d / n),
// whose exact terms do not exceed the exact mean. Both sums are reduce_sum's.
Tensor mse_mean(const Tensor& d, uint64_t count) {
  const auto total = reduce_sum(aten<"mul.Tensor">(d, d));
  const auto repair =
      aten<"logical_and">(aten<"logical_not">(finite(total)), aten<"all">(finite(d)));
  return where(repair, reduce_sum(aten<"mul.Tensor">(d, divide_by_count(d, count))),
                            divide_by_count(total, count));
}

// Tensor.mseLossBackward's slope 2d / n at .mean at each difference d: a finite d + d divided
// once by n, and otherwise d / n doubled. Both are 2d / n rounded once: a finite d + d is exact,
// and for n >= 2 so is the doubling of d / n, which stays normal at every count divide_by_count
// accepts (the quotient of a d with an overflowing double is subnormal only past 2^(emax - emin)).
Tensor mse_slope(const Tensor& d, uint64_t count) {
  const auto twice = add(d, d);
  const auto quotient = divide_by_count(d, count);
  return where(finite(twice), divide_by_count(twice, count), add(quotient, quotient));
}

// Huber.term at each prediction p and target t with the threshold delta, every operation in
// the buffers' dtype and in the rule's order: (|d| / 2) |d| below delta, else delta (|d| - delta /
// 2), or |delta p - delta t| - (delta / 2) delta where d = p - t is not finite, delta > 0 and that
// weighted difference is finite.
Tensor huber_terms(const Tensor& p, const Tensor& t, double delta) {
  return formula_of(pointwise::huber_terms, {p, t}, {delta});
}

// Tensor.huberLossBackward's slope at each difference d before the mean's division: d
// where |d| < delta, else delta, -delta or +0 by the sign of d (+0 at a NaN).
Tensor huber_slope(const Tensor& d, double delta) {
  return formula_of(pointwise::huber_slope, {d}, {delta});
}

// Numeric.mulDiv a b c without its recovery: the product x * y in two roundings of the factors
// (a / c, b) where both |c| > 1 and |a| > |b| hold or neither does, and (a, b / c) elsewhere, with
// a comparison with a NaN false. With it, a flag at each entry where a, b and c are finite, c is
// nonzero and QuotientArithmetic's native flags of the quotient or the product are raised: the
// value is not finite, or is below the least normal value in magnitude while the operands of its
// operation are nonzero. Numeric.mulDiv rounds the exact a * b / c once at those entries only.
std::pair<Tensor, Tensor> mul_div(const Tensor& a, const Tensor& b, const Tensor& c) {
  const auto shrinks = aten<"gt.Tensor">(aten<"abs">(c), scalar_for(c, 1.0));
  const auto larger = aten<"gt.Tensor">(aten<"abs">(a), aten<"abs">(b));
  const auto first = aten<"eq.Tensor">(shrinks, larger);
  const auto numerator = where(first, a, b);
  const auto quotient = aten<"div.Tensor">(numerator, c);
  const auto x = where(first, quotient, a);
  const auto y = where(first, b, quotient);
  auto product = aten<"mul.Tensor">(x, y);
  const auto dtype = product.scalar_type();
  int emax = 0;
  if (dtype == kDouble) emax = 1023;
  else if (dtype == kFloat || dtype == kBFloat16) emax = 127;
  else if (dtype == kHalf) emax = 15;
  else return {std::move(product), aten<"zeros_like">(first)};
  const double min_normal = std::ldexp(1.0, 1 - emax);
  const auto finite = [](const Tensor& v) { return aten<"isfinite">(v); };
  const auto nonzero = [](const Tensor& v) { return aten<"ne.Tensor">(v, scalar_for(v, 0.0)); };
  // The native flag of the result `v` of an operation whose operands are all nonzero where
  // `operands` holds.
  const auto flag = [&](const Tensor& v, const Tensor& operands) {
    return where(aten<"lt.Tensor">(aten<"abs">(v), scalar_for(v, min_normal)), operands,
                 aten<"logical_not">(finite(v)));
  };
  const auto raised = aten<"logical_or">(flag(quotient, nonzero(numerator)),
      flag(product, aten<"logical_and">(nonzero(x), nonzero(y))));
  const auto defined = aten<"logical_and">(
      aten<"logical_and">(finite(a), finite(b)), aten<"logical_and">(finite(c), nonzero(c)));
  return {std::move(product), aten<"logical_and">(raised, defined)};
}

// All generated calls share conversion, validation, device selection, and result ownership.
Tensor argument(b_lean_obj_arg object) { return flat(object); }
double argument(double scalar) { return scalar; }

void check_argument(int64_t& size, ScalarType& dtype, const Tensor& value) {
  if (size < 0) { size = value.numel(); dtype = value.scalar_type(); }
  require(value.numel() == size, "LibTorch buffer operation: size mismatch");
  require(value.scalar_type() == dtype, "LibTorch buffer operation: dtype mismatch");
}
void check_argument(int64_t&, ScalarType&, double) {}

const Tensor& rounded_argument(const Tensor& value, ScalarType) { return value; }
double rounded_argument(double value, ScalarType dtype) { return rounded(value, dtype); }

template <typename Function, typename... Args>
lean_obj_res call_buffer(Function&& function, Args... args) {
  return invoke([&]() {
    auto converted = std::make_tuple(argument(args)...);
    return std::apply([&](const auto&... values) {
      int64_t size = -1;
      ScalarType dtype = kFloat;
      (check_argument(size, dtype, values), ...);
      return box(function(rounded_argument(values, dtype)...));
    }, converted);
  });
}

}  // namespace

// Parentheses keep argument lists intact while expanding the signature macros.
#define TORCHLEAN_ARGUMENTS(...) __VA_ARGS__
#define TORCHLEAN_BUFFER_EXPORT(NAME, PARAMETERS, ARGUMENTS, FUNCTION) \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_##NAME PARAMETERS { \
    TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_##NAME, TORCHLEAN_ARGUMENTS ARGUMENTS); \
    return call_buffer(FUNCTION, TORCHLEAN_ARGUMENTS ARGUMENTS); \
  }
#define TORCHLEAN_UNARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg x), (x), \
      ([](const auto& x) { return EXPRESSION; }))
#define TORCHLEAN_BINARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg a, b_lean_obj_arg b), \
      (a, b), ([](const auto& a, const auto& b) { return EXPRESSION; }))
#define TORCHLEAN_TERNARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg c), \
      (a, b, c), ([](const auto& a, const auto& b, const auto& c) { return EXPRESSION; }))
#define TORCHLEAN_UNARY_SCALAR_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg x, double scalar), \
      (x, scalar), ([](const auto& x, double scalar) { return EXPRESSION; }))
#define TORCHLEAN_BINARY_SCALAR_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg a, b_lean_obj_arg b, double scalar), \
      (a, b, scalar), \
      ([](const auto& a, const auto& b, double scalar) { return EXPRESSION; }))
#define TORCHLEAN_VJP_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME##_bwd, (b_lean_obj_arg x, b_lean_obj_arg g), \
      (x, g), ([](const auto& x, const auto& g) { return EXPRESSION; }))

#include "operations.h"

#undef TORCHLEAN_VJP_EXPORT
#undef TORCHLEAN_BINARY_SCALAR_EXPORT
#undef TORCHLEAN_UNARY_SCALAR_EXPORT
#undef TORCHLEAN_TERNARY_EXPORT
#undef TORCHLEAN_BINARY_EXPORT
#undef TORCHLEAN_UNARY_EXPORT
#undef TORCHLEAN_ARGUMENTS
#undef TORCHLEAN_BUFFER_EXPORT

// `mul_div` of three buffers of one size and dtype, with each flagged entry the exact `a b / c`
// rounded once, recomputed on the device (`exact::quotient`): no flag is read on the host. In
// binary32 and binary64 one kernel computes both (`exact::mul_div`); the sixteen-bit formats take
// the composite, whose NaN words are ATen's conversions'.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mul_div(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg CObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mul_div, AObj, BObj, CObj);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto c = flat(CObj);
    same_size(a, b, "torchlean_cuda_buffer_mul_div: size mismatch");
    same_size(a, c, "torchlean_cuda_buffer_mul_div: size mismatch");
    const auto dtype = a.scalar_type();
    if ((dtype == kFloat || dtype == kDouble) && b.scalar_type() == dtype &&
        c.scalar_type() == dtype)
      return box(exact::mul_div(a, b, c));
    auto [value, flags] = mul_div(a, b, c);
    return box(exact::quotient(value, flags, a, b, c));
  });
}

// `exact::quotient` with the flags given: at each entry where `flags` is nonzero, the exact
// `a b / c` rounded once, and `ordinary`'s entry elsewhere, five buffers of one size and dtype. The
// flags are compared with zero on the device: no flag is read on the host.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_quotient_at(
    b_lean_obj_arg OrdinaryObj, b_lean_obj_arg FlagsObj, b_lean_obj_arg AObj, b_lean_obj_arg BObj,
    b_lean_obj_arg CObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_quotient_at, OrdinaryObj, FlagsObj, AObj, BObj, CObj);
  return invoke([&]() {
    const auto ordinary = flat(OrdinaryObj);
    const auto flags = flat(FlagsObj);
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto c = flat(CObj);
    for (const auto* t : {&flags, &a, &b, &c})
      same_size(ordinary, *t, "torchlean_cuda_buffer_quotient_at: size mismatch");
    for (const auto* t : {&a, &b, &c})
      require(t->scalar_type() == ordinary.scalar_type(),
              "torchlean_cuda_buffer_quotient_at: dtype mismatch");
    return box(exact::quotient(ordinary, aten<"ne.Tensor">(flags, scalar_for(flags, 0.0)), a, b,
                               c));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mse_mean(
    b_lean_obj_arg input, uint64_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mse_mean, input, count);
  return invoke([&] { return box(mse_mean(tensor(input), count)); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mse_slope(
    b_lean_obj_arg input, uint64_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mse_slope, input, count);
  return invoke([&] { return box(mse_slope(tensor(input), count)); });
}

// The values of a buffer in another native dtype, rounded once, on the buffer's device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_cast(
    b_lean_obj_arg XObj, uint8_t dtype) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_cast, XObj, dtype);
  return invoke([&]() {
    const auto x = flat(XObj);
    return box(narrowed(x, scalar_type(dtype)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_abs_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_abs_bwd, XObj, GObj);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_abs_bwd: size mismatch");
    // Context.sign: x itself at a zero or NaN, so a NaN propagates and a zero keeps its sign.
    return box(formula_of(pointwise::abs_bwd, {x, g}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_sqrt_clamp_negative_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_sqrt_clamp_negative_bwd, XObj, GObj);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_sqrt_clamp_negative_bwd: size mismatch");
    // The rule of Op.sqrt .clampNegative rounds g / (2 root) once and multiplies a zero factor
    // where x > 0 fails, which gives -0 at a negative g and a NaN at a nonfinite one.
    return box(formula_of(pointwise::sqrt_clamp_negative_bwd, {x, g}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_clamp(
    b_lean_obj_arg BObj, double lo, double hi) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_clamp, BObj, lo, hi);
  return invoke([&]() {
    const auto x = flat(BObj);
    // `Context.clamp`: minimum (maximum x lo) hi with 9.6's operations, so a NaN operand or bound
    // gives a NaN and, for a number x, lo > hi gives hi.
    return box(formula_of(pointwise::clamp, {x}, {lo, hi}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_clamp_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj, double lo, double hi) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_clamp_bwd, XObj, GObj, lo, hi);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_clamp_bwd: size mismatch");
    // `clampDerivative x lo hi * g`: the coefficient 1 or 0 times the cotangent.
    return box(formula_of(pointwise::clamp_bwd, {x, g}, {lo, hi}));
  });
}

// `Context.nanToNum`: a NaN to `nan`, an infinity to `posinf` above zero and `neginf` below, each
// replacement rounded to the dtype, and every other entry, a signed zero included, copied.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_nan_to_num(
    b_lean_obj_arg BObj, double nan, double posinf, double neginf) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_nan_to_num, BObj, nan, posinf, neginf);
  return invoke([&]() {
    const auto x = flat(BObj);
    return box(formula_of(pointwise::nan_to_num, {x}, {nan, posinf, neginf}));
  });
}

// `Tensor.nanToNumBackward`: the cotangent at a finite entry and `+0` at the others.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_nan_to_num_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_nan_to_num_bwd, XObj, GObj);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_nan_to_num_bwd: size mismatch");
    return box(formula_of(pointwise::nan_to_num_bwd, {x, g}));
  });
}

// Op.dropout in both passes: an entry is kept iff its uniform sample u is at least p (IEEE >=, so a
// NaN p keeps none); a kept entry is one IEEE division x / (1 - p), a dropped one x * 0 (NaN at an
// infinite or NaN x, -0 at a negative one), and every entry is +0 when p >= 1. The divisor is a
// device tensor, since ATen turns a CPU scalar divisor into a product with its rounded reciprocal.
// p is rounded to the dtype first; binary32 forms 1 - p in binary64 and rounds it once more, which
// is the binary32 difference (53 >= 2 * 24 + 2 bits).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_dropout(
    b_lean_obj_arg XObj, b_lean_obj_arg UObj, double probability) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_dropout, XObj, UObj, probability);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto u = flat(UObj);
    same_size(x, u, "torchlean_cuda_buffer_dropout: size mismatch");
    const auto dtype = x.scalar_type();
    const double p = rounded(probability, dtype);
    return box(formula_of(pointwise::dropout, {x, u}, {p, 1.0 - p}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_max_bwd(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_max_bwd, AObj, BObj, GObj, need);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto g = flat(GObj);
    same_size(a, b, "torchlean_cuda_buffer_max_bwd: size mismatch");
    same_size(a, g, "torchlean_cuda_buffer_max_bwd: size mismatch");
    return minmax_backward(a, b, g, true, need);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_min_bwd(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_min_bwd, AObj, BObj, GObj, need);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto g = flat(GObj);
    same_size(a, b, "torchlean_cuda_buffer_min_bwd: size mismatch");
    same_size(a, g, "torchlean_cuda_buffer_min_bwd: size mismatch");
    return minmax_backward(a, b, g, false, need);
  });
}

namespace {

// One Adam-family update by ATen's operations, for the 16-bit dtypes and for the tensors of
// `torchlean_host_adam_step`: the updated parameters and the two moments. It is the composition
// whose words the formulas `TorchLean.LibTorch.Pointwise.adamFirstMomentOf`, `adamSecondMomentOf`
// and `adamParameterOf` give, which the CUDA step runs in binary32 and binary64 (`adam_batch`).
// `decay` is none for Adam.
std::tuple<Tensor, Tensor, Tensor> adam_update(const Tensor& parameters, const Tensor& gradient,
    const Tensor& first_moment, const Tensor& second_moment, double beta1, double oneMinusBeta1,
    double beta2, double oneMinusBeta2, double firstMomentDenominator,
    double secondMomentDenominator, double epsilon, std::optional<double> decay,
    double updateScale) {
  // Preserve independent coefficients and round each in the parameter dtype.
  const auto dtype = parameters.scalar_type();
  const double beta1_f = rounded(beta1, dtype);
  const double one_minus_beta1_f = rounded(oneMinusBeta1, dtype);
  const double beta2_f = rounded(beta2, dtype);
  const double one_minus_beta2_f = rounded(oneMinusBeta2, dtype);
  const double first_correction = rounded(1.0 / firstMomentDenominator, dtype);
  const double second_correction = rounded(1.0 / secondMomentDenominator, dtype);
  const double epsilon_f = rounded(epsilon, dtype);
  const double update_scale = rounded(updateScale, dtype);

  // Each intermediate is made inside the step that needs it and goes when that step ends, so at
  // most a few parameter-sized temporaries are alive at once besides the inputs and the results.
  auto m = [&] {
    const auto m_scaled = aten<"mul.Tensor">(first_moment, scalar_for(first_moment, beta1_f));
    return axpy(m_scaled, gradient, one_minus_beta1_f);
  }();
  auto v = [&] {
    const auto g2 = aten<"mul.Tensor">(gradient, gradient);
    const auto v_scaled = aten<"mul.Tensor">(second_moment, scalar_for(second_moment, beta2_f));
    const auto finite_square =
        aten<"lt.Tensor">(g2, scalar_for(g2, std::numeric_limits<double>::infinity()));
    const auto ordinary = axpy(v_scaled, g2, one_minus_beta2_f);
    const auto weighted_square = aten<"mul.Tensor">(
        aten<"mul.Tensor">(gradient, scalar_for(gradient, one_minus_beta2_f)), gradient);
    return where(finite_square, ordinary, add(v_scaled, weighted_square));
  }();
  // Retain the ordinary host-computed reciprocal, but do not require it to fit the dtype.
  const auto correct_moment = [&](const Tensor& moment, double inverse, double divisor) {
    if (std::isfinite(inverse)) return aten<"mul.Tensor">(moment, scalar_for(moment, inverse));
    return aten<"div.Tensor">(moment, full_like(moment, rounded(divisor, dtype)));
  };
  const auto m_hat = correct_moment(m, first_correction, firstMomentDenominator);
  const auto denominator = [&] {
    const auto v_hat = correct_moment(v, second_correction, secondMomentDenominator);
    // The IEEE root of Buffer.sqrt (.unclamped), not Buffer.sqrt .clampNegative: a negative
    // v_hat stays NaN, where the CPU's Optimizer.correctedRMS clamps it to zero.
    auto corrected_root = math_function<"sqrt">(v_hat);
    const double second_divisor = rounded(secondMomentDenominator, dtype);
    if (second_divisor > 0) {
      const auto correction_root = math_function<"sqrt">(full({}, second_divisor, options(v)));
      const auto scaled_root = aten<"div.Tensor">(math_function<"sqrt">(v),
          correction_root);
      corrected_root = where(finite(v_hat), corrected_root, scaled_root);
    }
    return add(corrected_root, scalar_for(corrected_root, epsilon_f));
  }();
  // Keep a tensor denominator: ATen's scalar-divisor optimization uses a
  // rounded reciprocal followed by multiplication, which can change bits.
  const auto normalized_update = aten<"div.Tensor">(m_hat, denominator);
  // Adam passes none: even a zero coefficient turns an infinite parameter into NaN.
  const auto decayed_parameters =
      decay ? axpy(parameters, parameters, rounded(*decay, dtype)) : parameters;
  auto updated = axpy(decayed_parameters, normalized_update, update_scale);
  // The update can be in range where the finite quotient alone is not: there it is computed again
  // through whichever of `m_hat * update_scale` and `update_scale / denominator` is normal, and
  // added to the parameters, both at a quarter of their size where the update alone overflows
  // (`TorchLean.LibTorch.Pointwise.weightedQuotient`). A 16-bit dtype does so in binary32, where
  // the product of two binary16 values is normal.
  if (std::isfinite(update_scale)) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const auto both = [](const Tensor& a, const Tensor& b) { return aten<"logical_and">(a, b); };
    const auto negated = [](const Tensor& a) { return aten<"logical_not">(a); };
    const auto nonzero = [](const Tensor& t) {
      return aten<"ne.Tensor">(t, scalar_for(t, std::int64_t{0}));
    };
    const auto below = [](const Tensor& t, double bound) {
      return aten<"lt.Tensor">(aten<"abs">(t), scalar_for(t, bound));
    };
    const auto repair = [&] {
      const auto lost = aten<"logical_or">(
          negated(below(normalized_update, inf)),
          both(below(normalized_update, torchlean::min_normal(dtype)), nonzero(m_hat)));
      const auto given = both(below(decayed_parameters, inf), below(m_hat, inf));
      return both(lost, both(given, both(below(denominator, inf), nonzero(denominator))));
    }();
    const auto recovered = [&] {
      const auto wide = sixteen_bit(dtype) ? kFloat : dtype;
      const auto in = [](const Tensor& t, ScalarType type) {
        return t.scalar_type() == type ? t : aten<"to.dtype">(t, type);
      };
      const auto times = [](const Tensor& t, double c) {
        return aten<"mul.Tensor">(t, scalar_for(t, c));
      };
      const auto start = in(decayed_parameters, wide);
      const auto momentum = in(m_hat, wide);
      const auto divisor = in(denominator, wide);
      const auto product = times(momentum, update_scale);
      const auto ratio = aten<"div.Tensor">(full_like(divisor, update_scale), divisor);
      const auto normal = [&](const Tensor& t) {
        return both(below(t, inf), negated(below(t, torchlean::min_normal(wide))));
      };
      const auto through_ratio = both(negated(normal(product)), normal(ratio));
      const auto update = [&](double c) {
        return where(through_ratio, aten<"mul.Tensor">(momentum, times(ratio, c)),
                     aten<"div.Tensor">(times(product, c), divisor));
      };
      const auto whole = update(1.0);
      return in(where(below(whole, inf), add(start, whole),
                      times(add(times(start, 0.25), update(0.25)), 4.0)),
                dtype);
    }();
    updated = where(repair, recovered, updated);
  }
  return {std::move(updated), std::move(m), std::move(v)};
}

// The entries of a flat buffer that one `adam_update` takes at once. A longer buffer is updated in
// consecutive parts of this many entries, each written into the results, so the update's temporary
// memory is a few parts at most whatever the parameter's size, where one pass over a large
// parameter (a vocabulary table) holds several temporaries of its size. Every operation of the
// update is elementwise, so each entry has the bits it has in one pass.
constexpr int64_t kAdamPart = int64_t{1} << 22;

std::tuple<Tensor, Tensor, Tensor> adam_update_parts(const Tensor& parameters,
    const Tensor& gradient, const Tensor& first_moment, const Tensor& second_moment, double beta1,
    double oneMinusBeta1, double beta2, double oneMinusBeta2, double firstMomentDenominator,
    double secondMomentDenominator, double epsilon, std::optional<double> decay,
    double updateScale) {
  const int64_t count = parameters.numel();
  if (count <= kAdamPart)
    return adam_update(parameters, gradient, first_moment, second_moment, beta1, oneMinusBeta1,
        beta2, oneMinusBeta2, firstMomentDenominator, secondMomentDenominator, epsilon, decay,
        updateScale);
  auto updated = aten<"empty_like">(parameters);
  auto m = aten<"empty_like">(first_moment);
  auto v = aten<"empty_like">(second_moment);
  for (int64_t start = 0; start < count; start += kAdamPart) {
    const int64_t length = std::min(kAdamPart, count - start);
    const auto part = [&](const Tensor& t) { return aten<"narrow">(t, 0, start, length); };
    const auto [u, m_part, v_part] = adam_update(part(parameters), part(gradient),
        part(first_moment), part(second_moment), beta1, oneMinusBeta1, beta2, oneMinusBeta2,
        firstMomentDenominator, secondMomentDenominator, epsilon, decay, updateScale);
    aten<"copy_">(part(updated), u);
    aten<"copy_">(part(m), m_part);
    aten<"copy_">(part(v), v_part);
  }
  return {std::move(updated), std::move(m), std::move(v)};
}

// The decay of `DecayObj`, an `Option Float`.
std::optional<double> decay_of(b_lean_obj_arg DecayObj) {
  if (lean_is_scalar(DecayObj)) return std::nullopt;
  return lean_unbox_float(lean_ctor_get(DecayObj, 0));
}

// The length of `x` in a flat buffer: its own, rounded up to whole 512-byte blocks.
int64_t padded(const Tensor& x) {
  const int64_t block = 512 / static_cast<int64_t>(x.element_size());
  return (x.numel() + block - 1) / block * block;
}

// The bytes of the storage of `x`, and the address its storage starts at.
int64_t storage_bytes(const Tensor& x) {
  int64_t bytes = 0;
  check(aoti_torch_get_storage_size(x.get(), &bytes));
  return bytes;
}

uintptr_t storage_start(const Tensor& x) {
  return reinterpret_cast<uintptr_t>(x.const_data_ptr()) -
         static_cast<uintptr_t>(x.storage_offset()) * x.element_size();
}

// Whether `x` is not lazily negated: resolving the negation of such a tensor returns it.
bool plain(const Tensor& x) {
  return aten<"resolve_neg">(x).const_data_ptr() == x.const_data_ptr();
}

// Buffers updated together on one flat buffer that holds each at a multiple of 512 bytes, as
// aligned as an allocation of its own: their indices, their offsets there, and its length.
struct FlatGroup {
  std::vector<size_t> members;
  std::vector<int64_t> offsets;
  int64_t total = 0;
};

// The groups of the buffers `xs`: each joins the first group of its dtype whose first buffer
// `joins` it and whose buffers stay within 2^24 bytes together, or else starts one; a larger
// buffer is alone.
template <typename Joins>
std::vector<FlatGroup> flat_groups(const std::vector<Tensor>& xs, Joins joins) {
  constexpr int64_t most = int64_t{1} << 24;
  std::vector<FlatGroup> groups;
  for (size_t i = 0; i < xs.size(); ++i) {
    const auto& x = xs[i];
    const int64_t n = padded(x);
    size_t g = 0;
    while (g < groups.size() &&
           !((groups[g].total + n) * static_cast<int64_t>(x.element_size()) <= most &&
             xs[groups[g].members[0]].scalar_type() == x.scalar_type() &&
             joins(groups[g].members[0], i)))
      ++g;
    if (g == groups.size()) groups.emplace_back();
    groups[g].members.push_back(i);
    groups[g].offsets.push_back(groups[g].total);
    groups[g].total += n;
  }
  return groups;
}

// The flat buffer of the buffers `parts` of `group`. Parts that are the parts of an earlier
// result in this layout, and not lazily negated, are read where they are; others are
// concatenated, with zeros between them.
Tensor flat_of(const std::vector<Tensor>& parts, const FlatGroup& group) {
  const auto& first = parts[group.members[0]];
  const auto element = static_cast<int64_t>(first.element_size());
  bool laid_out = storage_bytes(first) == group.total * element;
  for (size_t k = 0; k < group.members.size() && laid_out; ++k) {
    const auto& part = parts[group.members[k]];
    // The storage of `first`: the same start and, as that storage has no other, size.
    laid_out = part.is_contiguous() && plain(part) &&
               storage_start(part) == storage_start(first) &&
               storage_bytes(part) == storage_bytes(first) &&
               part.storage_offset() == group.offsets[k];
  }
  if (laid_out) return aten<"as_strided">(first, {group.total}, {1}, 0);
  std::optional<Tensor> zeros;
  std::vector<Tensor> pieces;
  for (const auto i : group.members) {
    pieces.push_back(parts[i]);
    const int64_t gap = padded(parts[i]) - parts[i].numel();
    if (gap == 0) continue;
    if (!zeros) zeros = aten<"zeros">({512 / element}, options(first));
    pieces.push_back(aten<"narrow">(*zeros, 0, 0, gap));
  }
  return aten<"cat">(pieces);
}

}  // namespace

// The entries `start` to `start + length - 1` of the contiguous one-dimensional `flat`, as a view
// made without a call of the dispatcher (`aoti_torch__reinterpret_tensor`, which adds `start` to the
// offset of `flat`).
Tensor part_of(const Tensor& flat, int64_t start, int64_t length) {
  const int64_t stride = 1;
  AtenTensorHandle result = nullptr;
  check(aoti_torch__reinterpret_tensor(flat.get(), 1, &length, &stride, start, &result));
  return Tensor(result);
}

namespace {

// The formula on its tensor inputs `input(0, i)`, `input(1, i)`, ... for every `i` in `members`,
// all of one dtype, by one launch of its kernel over parts, which reads each
// buffer where it is: `results[i]` for every such `i`. With `shared` the results of up to 2^24
// bytes together are parts of one new buffer (`flat_groups`), each at a multiple of 512 bytes with
// zeros between them, and a larger one has a buffer of its own; without, every result does.
template <typename Input>
void run_batch(const pointwise::Formula& formula, const std::vector<size_t>& members,
               const Input& input,
               const std::vector<uint64_t>& constants, bool shared,
               std::vector<std::optional<Tensor>>& results) {
  if (members.empty()) return;
  std::vector<PointwisePart> parts;
  uint64_t total = 0;
  // The copies `readable` makes of a lazily negated or strided operand, held until the launch is
  // queued.
  std::vector<Tensor> held;
  std::vector<Tensor> first;
  for (const auto i : members) first.push_back(input(0, i));
  const auto dtype = first[0].scalar_type();
  const auto element = static_cast<int64_t>(first[0].element_size());
  for (const auto& group : flat_groups(first, [&](size_t, size_t) { return shared; })) {
    // A buffer alone gets a result of its own size; a group, one buffer with its padding.
    const bool alone = group.members.size() == 1;
    const auto& like = first[group.members[0]];
    const auto output = alone ? aten<"empty_like">(like)
                              : aten<"empty.memory_format">({group.total}, options(like));
    for (size_t k = 0; k < group.members.size(); ++k) {
      const auto i = members[group.members[k]];
      const int64_t n = first[group.members[k]].numel();
      std::vector<const void*> addresses;
      for (size_t j = 0; j < formula.tensors; ++j)
        addresses.push_back(held.emplace_back(readable(input(j, i))).const_data_ptr());
      parts.push_back({total + static_cast<uint64_t>(group.offsets[k]), static_cast<uint64_t>(n),
                       static_cast<char*>(output.mutable_data_ptr()) + group.offsets[k] * element,
                       std::move(addresses)});
      results[i] = alone ? output : part_of(output, group.offsets[k], n);
    }
    total += static_cast<uint64_t>(alone ? like.numel() : group.total);
  }
  run_pointwise_parts(formula, dtype, parts, total, constants);
}

}  // namespace

// `mean_update` of `means[i]` and `samples[i]` for every `i`, with one weight: one launch of the
// kernel of `TorchLean.LibTorch.Pointwise.meanUpdate` per dtype computes every result (`run_batch`,
// whose results share buffers). The operations are elementwise, so every result has the bits of its
// own update.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mean_updates(
    b_lean_obj_arg MeansObj, b_lean_obj_arg SamplesObj, double weight) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mean_updates, MeansObj, SamplesObj, weight);
  return invoke([&]() {
    const size_t count = lean_array_size(MeansObj);
    require(lean_array_size(SamplesObj) == count, "LibTorch running means: count mismatch");
    std::vector<Tensor> means, samples;
    std::vector<std::optional<Tensor>> results(count);
    std::map<ScalarType, std::vector<size_t>> groups;
    for (size_t i = 0; i < count; ++i) {
      means.push_back(flat(lean_array_get_core(MeansObj, i)));
      samples.push_back(flat(lean_array_get_core(SamplesObj, i)));
      same_size(means[i], samples[i], "LibTorch running means: size mismatch");
      const auto dtype = means[i].scalar_type();
      // As for one update, the weight is first rounded to the buffers' dtype.
      require_weight(rounded(weight, dtype));
      groups[dtype].push_back(i);
    }
    for (const auto& [dtype, members] : groups) {
      run_batch(pointwise::mean_update, members,
                [&](size_t j, size_t i) -> const Tensor& { return j == 0 ? means[i] : samples[i]; },
                mean_constants(rounded(weight, dtype), dtype), true, results);
    }
    lean_object* array = lean_alloc_array(count, count);
    for (size_t i = 0; i < count; ++i) lean_array_set_core(array, i, box(std::move(*results[i])));
    return array;
  });
}

namespace {

// The formula of `pointwise_kernels.h` named `name`, found in a table made on first use.
const pointwise::Formula& pointwise_named(std::string_view name) {
  static const auto* const table = [] {
    auto* made = new std::unordered_map<std::string_view, const pointwise::Formula*>();
    for (const auto* formula : pointwise::formulas) made->emplace(formula->name, formula);
    return made;  // never destroyed
  }();
  const auto found = table->find(name);
  TORCHLEAN_CHECK(found != table->end(), "pointwise kernel: no formula named ", name);
  return *found->second;
}

}  // namespace

// `Buffer.pointwise`: the formula `NameObj` on the buffers `InputsObj` of one dtype, size and
// device, with the binary64 values of `ConstantsObj` rounded to that dtype as
// its constants, by one launch of its kernel (`run_pointwise`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_pointwise(
    b_lean_obj_arg NameObj, b_lean_obj_arg InputsObj, b_lean_obj_arg ConstantsObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_pointwise, NameObj, InputsObj, ConstantsObj);
  return invoke([&]() {
    const auto& formula = pointwise_named(
        std::string_view(lean_string_cstr(NameObj), lean_string_size(NameObj) - 1));
    std::vector<Tensor> inputs;
    inputs.reserve(lean_array_size(InputsObj));
    for (size_t i = 0; i < lean_array_size(InputsObj); ++i)
      inputs.push_back(flat(lean_array_get_core(InputsObj, i)));
    require(!inputs.empty(), "pointwise kernel: no input");
    const auto dtype = inputs.front().scalar_type();
    const auto* values = lean_float_array_cptr(ConstantsObj);
    std::vector<uint64_t> words;
    for (size_t k = 0; k < lean_sarray_size(ConstantsObj); ++k)
      words.push_back(constant_word(rounded(values[k], dtype), dtype));
    return box(run_pointwise(formula, std::move(inputs), words));
  });
}

namespace {

// The arguments that every buffer of one call of an Adam step shares.
struct AdamConstants {
  double beta1, one_minus_beta1, beta2, one_minus_beta2, epsilon;
  std::optional<double> decay;  // none for Adam
  double update_scale;
};

using AdamResult = std::tuple<Tensor, Tensor, Tensor>;

// The Adam step of the buffers at every `i`, with the bias-correction denominators
// `first_denominators[i]` and `second_denominators[i]`: the updated parameters and moments. In
// binary32 and binary64 the buffers of one dtype and one pair of denominators, bit for bit, take
// one launch of each of the kernels `adam_first_moment`, `adam_second_moment` and
// `adam_parameter` of `TorchLean.LibTorch.Pointwise` (`run_batch`). In the 16-bit dtypes the
// buffers that would share one are updated by `adam_update` on their flat buffer (`flat_of`).
// Either way the new moments are parts of flat buffers and each updated parameter has a storage of
// its own, as a replay region needs of the buffers it reads from outside.
std::vector<AdamResult> adam_batch(const std::vector<Tensor>& parameters,
    const std::vector<Tensor>& gradients, const std::vector<Tensor>& first_moments,
    const std::vector<Tensor>& second_moments, const double* first_denominators,
    const double* second_denominators, const AdamConstants& c) {
  const size_t count = parameters.size();
  const auto same_denominators = [&](size_t i, size_t j) {
    return std::bit_cast<uint64_t>(first_denominators[i]) ==
               std::bit_cast<uint64_t>(first_denominators[j]) &&
           std::bit_cast<uint64_t>(second_denominators[i]) ==
               std::bit_cast<uint64_t>(second_denominators[j]);
  };
  std::vector<std::optional<Tensor>> updated(count), m(count), v(count);
  std::vector<std::vector<size_t>> classes;
  for (size_t i = 0; i < count; ++i) {
    const auto dtype = parameters[i].scalar_type();
    if (sixteen_bit(dtype)) continue;
    const auto found = std::find_if(classes.begin(), classes.end(), [&](const auto& members) {
      return parameters[members[0]].scalar_type() == dtype && same_denominators(members[0], i);
    });
    (found == classes.end() ? classes.emplace_back() : *found).push_back(i);
  }
  for (const auto& members : classes) {
    const auto dtype = parameters[members[0]].scalar_type();
    const double d1 = first_denominators[members[0]], d2 = second_denominators[members[0]];
    // Each constant is rounded once to the dtype; a reciprocal is first formed in binary64.
    const auto words = [&](std::initializer_list<double> values) {
      std::vector<uint64_t> out;
      for (const double value : values) out.push_back(constant_word(rounded(value, dtype), dtype));
      return out;
    };
    const auto with_gradient = [&](const std::vector<Tensor>& moments) {
      return [&](size_t j, size_t i) -> const Tensor& { return j == 0 ? gradients[i] : moments[i]; };
    };
    run_batch(pointwise::adam_first_moment, members, with_gradient(first_moments),
              words({c.beta1, c.one_minus_beta1}), true, m);
    run_batch(pointwise::adam_second_moment, members, with_gradient(second_moments),
              words({c.beta2, c.one_minus_beta2}), true, v);
    run_batch(pointwise::adam_parameter, members,
              [&](size_t j, size_t i) -> const Tensor& {
                return j == 0 ? parameters[i] : j == 1 ? *m[i] : *v[i];
              },
              words({1.0 / d1, d1, 1.0 / d2, d2, c.epsilon, c.decay ? 1.0 : 0.0,
                     c.decay.value_or(0.0), c.update_scale}),
              false, updated);
  }
  for (const auto& group : flat_groups(parameters, same_denominators)) {
    const auto first = group.members[0];
    if (!sixteen_bit(parameters[first].scalar_type())) continue;
    const bool alone = group.members.size() == 1;
    const auto whole = [&](const std::vector<Tensor>& xs) {
      return alone ? xs[first] : flat_of(xs, group);
    };
    const auto [p, m_flat, v_flat] = adam_update_parts(whole(parameters), whole(gradients),
        whole(first_moments), whole(second_moments), c.beta1, c.one_minus_beta1, c.beta2,
        c.one_minus_beta2, first_denominators[first], second_denominators[first], c.epsilon,
        c.decay, c.update_scale);
    for (size_t k = 0; k < group.members.size(); ++k) {
      const auto i = group.members[k];
      const int64_t n = parameters[i].numel();
      updated[i] = alone ? p : aten<"clone">(part_of(p, group.offsets[k], n));
      m[i] = alone ? m_flat : part_of(m_flat, group.offsets[k], n);
      v[i] = alone ? v_flat : part_of(v_flat, group.offsets[k], n);
    }
  }
  std::vector<AdamResult> results;
  for (size_t i = 0; i < count; ++i)
    results.emplace_back(std::move(*updated[i]), std::move(*m[i]), std::move(*v[i]));
  return results;
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_adam_step(
    b_lean_obj_arg ParametersObj,
    b_lean_obj_arg GradientObj,
    b_lean_obj_arg FirstMomentObj,
    b_lean_obj_arg SecondMomentObj,
    double beta1,
    double oneMinusBeta1,
    double beta2,
    double oneMinusBeta2,
    double firstMomentDenominator,
    double secondMomentDenominator,
    double epsilon,
    b_lean_obj_arg DecayObj,
    double updateScale) {
  return invoke([&]() {
    const auto parameters = flat(ParametersObj);
    const auto gradient = flat(GradientObj);
    const auto first_moment = flat(FirstMomentObj);
    const auto second_moment = flat(SecondMomentObj);
    for (const auto* other : {&gradient, &first_moment, &second_moment})
      same_size(parameters, *other, "torchlean_cuda_buffer_adam_step: size mismatch");
    auto results = adam_batch({parameters}, {gradient}, {first_moment}, {second_moment},
        &firstMomentDenominator, &secondMomentDenominator,
        {beta1, oneMinusBeta1, beta2, oneMinusBeta2, epsilon, decay_of(DecayObj), updateScale});
    auto& [updated, m, v] = results[0];
    return product(std::move(updated), std::move(m), std::move(v));
  });
}

// `adam_step` of the buffers at every index `i`, with the two denominators at `i` (`adam_batch`).
// The operations are elementwise, so every result has the bits of its own update.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_adam_steps(
    b_lean_obj_arg ParametersObj, b_lean_obj_arg GradientsObj, b_lean_obj_arg FirstMomentsObj,
    b_lean_obj_arg SecondMomentsObj, double beta1, double oneMinusBeta1, double beta2,
    double oneMinusBeta2, b_lean_obj_arg FirstMomentDenominatorsObj,
    b_lean_obj_arg SecondMomentDenominatorsObj, double epsilon, b_lean_obj_arg DecayObj,
    double updateScale) {
  return invoke([&]() {
    const size_t count = lean_array_size(ParametersObj);
    require(lean_array_size(GradientsObj) == count && lean_array_size(FirstMomentsObj) == count &&
                lean_array_size(SecondMomentsObj) == count &&
                lean_sarray_size(FirstMomentDenominatorsObj) == count &&
                lean_sarray_size(SecondMomentDenominatorsObj) == count,
            "torchlean_cuda_buffer_adam_steps: count mismatch");
    std::vector<Tensor> parameters, gradients, first_moments, second_moments;
    for (size_t i = 0; i < count; ++i) {
      parameters.push_back(flat(lean_array_get_core(ParametersObj, i)));
      gradients.push_back(flat(lean_array_get_core(GradientsObj, i)));
      first_moments.push_back(flat(lean_array_get_core(FirstMomentsObj, i)));
      second_moments.push_back(flat(lean_array_get_core(SecondMomentsObj, i)));
      for (const auto* other : {&gradients[i], &first_moments[i], &second_moments[i]})
        same_size(parameters[i], *other, "torchlean_cuda_buffer_adam_steps: size mismatch");
    }
    auto results = adam_batch(parameters, gradients, first_moments, second_moments,
        lean_float_array_cptr(FirstMomentDenominatorsObj),
        lean_float_array_cptr(SecondMomentDenominatorsObj),
        {beta1, oneMinusBeta1, beta2, oneMinusBeta2, epsilon, decay_of(DecayObj), updateScale});
    lean_object* array = lean_alloc_array(count, count);
    for (size_t i = 0; i < count; ++i) {
      auto& [updated, m, v] = results[i];
      lean_array_set_core(array, i, product(std::move(updated), std::move(m), std::move(v)));
    }
    return array;
  });
}

// The buffers `parts`, of one dtype on one device, as one flat buffer in the layout `flat_groups`
// gives one group: each part at a multiple of 512 bytes, zeros between them. Parts that are already
// the parts of such a buffer in this layout are read where they are (`flat_of`), so a state kept as
// the parts of a flat buffer is not copied again; one part is returned as it is.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_flatten(b_lean_obj_arg PartsObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_flatten, PartsObj);
  return invoke([&]() {
    const size_t count = lean_array_size(PartsObj);
    require(count > 0, "torchlean_cuda_buffer_flatten: no parts");
    std::vector<Tensor> parts;
    FlatGroup group;
    for (size_t i = 0; i < count; ++i) {
      parts.push_back(flat(lean_array_get_core(PartsObj, i)));
      require(parts[i].scalar_type() == parts[0].scalar_type(),
              "torchlean_cuda_buffer_flatten: parts of two dtypes");
      require(parts[i].device() == parts[0].device(),
              "torchlean_cuda_buffer_flatten: parts on two devices");
      group.members.push_back(i);
      group.offsets.push_back(group.total);
      group.total += padded(parts[i]);
    }
    if (count == 1) return box(std::move(parts[0]));
    return box(flat_of(parts, group));
  });
}

// The parts of `flat` in the layout `torchlean_cuda_buffer_flatten` gives buffers of the sizes of
// `like`: views of `flat`, or each a copy of its own when `copy`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_unflatten(
    b_lean_obj_arg FlatObj, b_lean_obj_arg LikeObj, uint8_t copy) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_unflatten, FlatObj, LikeObj, copy);
  return invoke([&]() {
    const auto whole = flat(FlatObj);
    const size_t count = lean_array_size(LikeObj);
    std::vector<Tensor> parts;
    int64_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
      const auto like = flat(lean_array_get_core(LikeObj, i));
      require(like.scalar_type() == whole.scalar_type(),
              "torchlean_cuda_buffer_unflatten: a part of another dtype");
      const int64_t n = like.numel();
      require(offset + n <= whole.numel(), "torchlean_cuda_buffer_unflatten: the buffer is short");
      auto part = aten<"narrow">(whole, 0, offset, n);
      parts.push_back(copy ? aten<"clone">(part) : std::move(part));
      offset += padded(like);
    }
    lean_object* array = lean_alloc_array(count, count);
    for (size_t i = 0; i < count; ++i) lean_array_set_core(array, i, box(std::move(parts[i])));
    return array;
  });
}

// The optimizer steps on the host (`Buffer.axpyHost`, `Buffer.adamStepHost`): values held in host
// memory as the little-endian words of a dtype, the layout of `Buffer.toBytesIO`, updated by the
// code of `axpy` and of the Adam step on the CPU's tensors. A malformed operand, or the encoded
// dtype (`scalar_type` rejects it), is an IO error.
extern "C" LEAN_EXPORT lean_obj_res torchlean_host_axpy(
    b_lean_obj_arg A, b_lean_obj_arg B, uint8_t dtype, double c) {
  return io([&] {
    on(host_index);
    const auto type = scalar_type(dtype);
    const auto a = host_words(A, type, "host axpy: the bytes are not whole words of the dtype");
    const auto b = host_words(B, type, "host axpy: the bytes are not whole words of the dtype");
    TORCHLEAN_CHECK(a.numel() == b.numel(), "host axpy: operands of one size expected");
    return word_bytes(axpy(a, b, c));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_host_adam_step(
    b_lean_obj_arg ParametersObj, b_lean_obj_arg GradientObj, b_lean_obj_arg FirstMomentObj,
    b_lean_obj_arg SecondMomentObj, uint8_t dtype, double beta1, double oneMinusBeta1,
    double beta2, double oneMinusBeta2, double firstMomentDenominator,
    double secondMomentDenominator, double epsilon, b_lean_obj_arg DecayObj,
    double updateScale) {
  return io([&] {
    on(host_index);
    const auto type = scalar_type(dtype);
    const auto words = [&](b_lean_obj_arg bytes) {
      return host_words(bytes, type, "host Adam step: the bytes are not whole words of the dtype");
    };
    const auto parameters = words(ParametersObj);
    const auto gradient = words(GradientObj);
    const auto first_moment = words(FirstMomentObj);
    const auto second_moment = words(SecondMomentObj);
    TORCHLEAN_CHECK(gradient.numel() == parameters.numel() &&
                        first_moment.numel() == parameters.numel() &&
                        second_moment.numel() == parameters.numel(),
                    "host Adam step: the parameters, gradient and moments differ in length");
    const auto [updated, m, v] = adam_update_parts(parameters, gradient, first_moment,
        second_moment, beta1, oneMinusBeta1, beta2, oneMinusBeta2, firstMomentDenominator,
        secondMomentDenominator, epsilon, decay_of(DecayObj), updateScale);
    // Contiguous before any Lean array is made, so that a failure leaks none.
    const auto u = host_copy(updated), m_host = host_copy(m), v_host = host_copy(v);
    return cons(word_bytes(u), cons(word_bytes(m_host), word_bytes(v_host)));
  });
}

}  // namespace torchlean::elementwise

// Tensor operations

// These functions evaluate TorchLean's buffer operations and selected VJPs. The
// Lean tape owns differentiation; invoke() disables native graph recording.

namespace torchlean::operators {

namespace {

using namespace torchlean;

constexpr double kNegativeInfinity = -std::numeric_limits<double>::infinity();

Tensor device_indices(const std::vector<int64_t>& values, const Tensor& like) {
  // The indices are copied into pinned memory first, so no GPU operation reads the host vector,
  // and the transfer does not block the host; ATen keeps the pinned block until it has run, and a
  // replay's graphs keep the staging the replay gives them.
  auto* staged = torchlean::replay::pinned(kLong, values.size());
  const auto host =
      staged ? *staged : pinned_host(static_cast<int64_t>(values.size()), kLong);
  if (!values.empty())
    std::memcpy(host.mutable_data_ptr(), values.data(), values.size() * sizeof(int64_t));
  profiler::counts.upload_bytes += values.size() * sizeof(int64_t);
  return aten<"to.dtype_layout">(host, options(like).dtype(kLong), true, true);
}

// The number of a native dtype among the kernels generated for each: 0 to 3.
size_t format_code(ScalarType dtype) {
  return dtype == kFloat ? 0 : dtype == kDouble ? 1 : dtype == kHalf ? 2 : 3;
}

// How a scatter folds its updates into an entry (`scatter_outer`): adds, or
// takes IEEE 754-2019's maximum or minimum of the running value and the update
// (`Context.maximum`/`Context.minimum`: a NaN operand gives that NaN quieted, the running value's
// first, and `+0` is above `-0`).
enum class Fold { sum, maximum, minimum };

// The CUDA source of `combine(acc, x)` of `fold` in `type` ("float" or "double"): IEEE maximum or
// minimum as above, by the bits of the operands (no header is needed).
std::string extremum_source(Fold fold, const std::string& type) {
  const bool single = type == "float";
  const std::string bits = single ? "__float_as_int" : "__double_as_longlong";
  const std::string back = single ? "__int_as_float" : "__longlong_as_double";
  const std::string quiet = single ? "0x00400000" : "0x0008000000000000LL";
  const bool maximum = fold == Fold::maximum;
  return "__device__ " + type + " quiet(" + type + " a) { return " + back + "(" + bits +
         "(a) | " + quiet + "); }\n"
         "__device__ " + type + " combine(" + type + " a, " + type + " b) {\n"
         "  if (a != a) return quiet(a);\n"
         "  if (b != b) return quiet(b);\n"
         "  if (" + (maximum ? "b > a" : "a > b") + ") return b;\n"
         "  if (" + (maximum ? "a > b" : "b > a") + ") return a;\n"
         "  return (" + (maximum ? "" : "!") + "(" + bits + "(a) < 0) && " + (maximum ? "!" : "") +
         "(" + bits + "(b) < 0)) ? b : a;\n"
         "}\n";
}

// The sums of segments of the rows of a rank-two input, each column of a segment folded in order
// from `initial`: a segment of rows r, r + 1, ... gives (((initial + data[r, c]) + data[r + 1, c])
// + ...) in column c, one rounding per row. CUDA segment_reduce computes this "sum" of a rank-two
// input on axis 0 (segment_reduce_forward_kernel in aten/src/ATen/native/cuda/SegmentReduce.cu,
// with a CUB reduction at rank one), but its `str reduce` and `Scalar? initial` cannot
// pass the stable dispatcher, and ATen does not promise the order. A generated kernel therefore
// folds each column of a segment in one thread, in each of the four native dtypes
// (`exact::segments`). TorchLeanTest.CUDA.Numerics checks the order.
// The launch does not wait, so a replay region captures it.
Tensor ordered_segments(const Tensor& data, const std::vector<int64_t>& lengths,
                        double initial = 0.0) {
  require(data.dim() == 2, "LibTorch kernels: ordered segments need rank two");
  const auto dtype = data.scalar_type();
  require(native_real(dtype), "LibTorch kernels: ordered segments need a native real input");
  std::vector<int64_t> offsets{0};
  for (const int64_t length : lengths) {
    require(length >= 0 && length <= data.size(0) - offsets.back(),
            "LibTorch kernels: segment lengths must partition the rows");
    offsets.push_back(offsets.back() + length);
  }
  require(offsets.back() == data.size(0),
          "LibTorch kernels: segment lengths must partition the rows");
  return exact::segments(data, device_indices(offsets, data),
                         static_cast<uint64_t>(lengths.size()), initial);
}

Tensor ordered_columns(const Tensor& matrix) {
  // The fold of a single row is `0 + x`, one launch.
  if (matrix.size(0) == 1) {
    const auto row = torchlean::reshape(matrix, {matrix.size(1)});
    return add(row, scalar_for(row, 0.0));
  }
  return torchlean::reshape(ordered_segments(matrix, {matrix.size(0)}), {matrix.size(1)});
}

Tensor column_sum(const Tensor& matrix, bool ordered) {
  return ordered ? ordered_columns(matrix) : aten<"sum.dim_IntList">(matrix, {0});
}

struct BroadcastShape {
  std::vector<int64_t> input;
  std::vector<int64_t> output;
  std::vector<int64_t> map;
  // The stride with which each output axis reads the row-major input, `0` where it repeats it.
  std::vector<int64_t> strides;
  // Whether the output axes read the input's axes in the input's order.
  bool ordered = true;
};

BroadcastShape broadcast_shape(b_lean_obj_arg input, b_lean_obj_arg output,
                               b_lean_obj_arg map) {
  BroadcastShape result;
  result.input = shape_array(input);
  result.output = shape_array(output);
  require(lean_is_array(const_cast<lean_object*>(map)),
          "LibTorch kernels: expected Array Nat axis map");
  result.map = dimensions(map, "LibTorch kernels: axis map exceeds UInt32");
  require(result.map.size() == result.output.size(),
          "LibTorch kernels: axis map rank mismatch");
  std::vector<bool> seen(result.input.size(), false);
  std::vector<int64_t> strides(result.input.size(), 1);
  for (size_t axis = strides.size(); axis-- > 1;)
    strides[axis - 1] = strides[axis] * result.input[axis];
  int64_t last = -1;
  for (size_t axis = 0; axis < result.output.size(); ++axis) {
    const int64_t mapped = result.map[axis];
    require(mapped <= static_cast<int64_t>(result.input.size()),
            "LibTorch kernels: broadcast axis out of range");
    if (mapped == 0) {
      result.strides.push_back(0);
      continue;
    }
    const int64_t source = mapped - 1;
    require(!seen[source], "LibTorch kernels: repeated broadcast input axis");
    seen[source] = true;
    const int64_t dim = result.input[source];
    require(dim == 1 || dim == result.output[axis],
            "LibTorch kernels: incompatible broadcast dimension");
    result.strides.push_back(dim == 1 ? 0 : strides[source]);
    result.ordered = result.ordered && last < source;
    last = source;
  }
  require(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }),
          "LibTorch kernels: broadcast omits an input axis");
  return result;
}

// The positions `base[i] + rest[j]` of an outer sum, in row-major order of `(i, j)`, on the
// operation's device: the host gives the `T` bases and the `R` offsets as arrays, both through the
// device cache of constants (`cached_naturals`), and the device forms the `T * R` sums. An array
// the cache holds is not uploaded again: the bases of index data that do not change (a graph's
// edges, relative-position buckets), which the entries take from `Positions.memo` as the same array
// at every call, and the arrays a pullback reads again; inside a replay region both are re-staged
// at every replay. No index value is read on the host. Each piece is first clamped to 2^62 - 1, so
// the sums stay below 2^63 and do not wrap: a sum with a piece at or past that is a position past
// the end of every buffer (a zero read, a dropped update), as the sum itself would be. The typed
// entries form positions below 2^32, where the clamp changes nothing.
Tensor outer_positions(b_lean_obj_arg base, b_lean_obj_arg rest) {
  const auto piece = [](b_lean_obj_arg array) {
    const auto x = cached_naturals(array, kLong);
    return aten<"minimum">(x, scalar_for(x, (INT64_C(1) << 62) - 1));
  };
  const auto b = piece(base);
  const auto r = piece(rest);
  return torchlean::reshape(add(aten<"unsqueeze">(b, 1), aten<"unsqueeze">(r, 0)),
                         {b.numel() * r.numel()});
}

// The naturals of `array` read on the host, each clamped to 2^62 - 1 as `outer_positions` clamps
// its pieces on the device, so the sum of two is below 2^63 and a clamped sum is past the end of
// every buffer.
std::vector<int64_t> clamped_naturals(b_lean_obj_arg array) {
  constexpr size_t top = (size_t{1} << 62) - 1;
  const size_t n = lean_array_size(array);
  std::vector<int64_t> result;
  result.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    b_lean_obj_arg x = lean_array_get_core(array, i);
    result.push_back(static_cast<int64_t>(lean_is_scalar(x) && lean_unbox(x) < top ? lean_unbox(x)
                                                                                : top));
  }
  return result;
}

// The number of positions of the outer sum of `base` and `rest`, checked against the size limit.
int64_t outer_count(b_lean_obj_arg base, b_lean_obj_arg rest) {
  require(lean_is_array(const_cast<lean_object*>(base)) &&
              lean_is_array(const_cast<lean_object*>(rest)),
          "LibTorch kernels: expected Array Nat positions");
  return static_cast<int64_t>(element_count({static_cast<int64_t>(lean_array_size(base)),
                                             static_cast<int64_t>(lean_array_size(rest))}));
}

// The entries of the flat nonempty `input` at the device positions `positions`; a position at or
// past the end reads zero.
Tensor gather_at(const Tensor& input, const Tensor& positions) {
  const int64_t count = input.numel();
  const auto valid = aten<"lt.Tensor">(positions, scalar_for(positions, count));
  const auto gathered = aten<"index_select">(
      torchlean::reshape(input, {count}), 0,
      aten<"minimum">(positions, scalar_for(positions, count - 1)));
  // Multiplication by zero would leak NaNs from the clamped source entry.
  return aten<"masked_fill.Tensor">(gathered, aten<"logical_not">(valid),
                                    scalar_for(gathered, std::int64_t{0}));
}

// The C type of the words of a native dtype of `width` bytes, which a copy moves unchanged.
std::string word_type(size_t width) {
  return width == 2 ? "unsigned short" : width == 4 ? "unsigned int" : "unsigned long long";
}

// The entries of the flat `input` at the positions `base[i] + rest[j]`, row-major in `(i, j)`; a
// position at or past the end reads zero. `index` holds the bases in binary64 (`resident_naturals`)
// and `rest` goes up through the device cache of constants, each piece clamped to 2^62 - 1 as
// `outer_positions` clamps it. One generated kernel forms, checks and reads every position on the
// device, thread `k` the position of entry `k`, and copies the word there (zero bits, `+0`, past the
// end), so the result is a function of the arrays' sizes and the device values alone.
Tensor gather_outer(const Tensor& input, const Tensor& index, b_lean_obj_arg rest) {
  const auto entries = static_cast<int64_t>(element_count(
      {index.numel(), static_cast<int64_t>(lean_array_size(rest))}));
  if (input.numel() == 0 || entries == 0) return aten<"zeros">({entries}, options(input));
  const auto b = aten<"contiguous">(index);
  const auto r = cached_naturals(rest, kLong);
  const auto x = aten<"contiguous">(torchlean::reshape(input, {input.numel()}));
  auto out = aten<"empty.memory_format">({entries}, options(input));
  const size_t width = x.element_size();
  const auto& source = kernel_text_of<9>(width, [&]() -> std::string {
    const auto word = word_type(width);
    return "extern \"C\" __global__ void torchlean_kernel(const " + word +
      "* x, const double* base, const long long* rest, " + word +
      "* out, unsigned long long count, unsigned long long r, unsigned long long n) {\n"
      "  const unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (k >= n) return;\n"
      "  const unsigned long long top = (1ULL << 62) - 1, i = r == 1 ? k : k / r;\n"
      "  const unsigned long long a = (unsigned long long)base[i];\n"
      "  const unsigned long long c = (unsigned long long)rest[k - i * r];\n"
      "  const unsigned long long p = (a < top ? a : top) + (c < top ? c : top);\n"
      "  out[k] = p < count ? x[p] : (" + word + ")0;\n"
      "}\n";
  });
  const auto n = static_cast<uint64_t>(entries);
  std::vector<launch> launches{{n, {address(x), address(b), address(r),
                                    reinterpret_cast<uint64_t>(out.mutable_data_ptr()),
                                    static_cast<uint64_t>(x.numel()),
                                    static_cast<uint64_t>(r.numel()), n}}};
  enqueue_rows(source, launches, {x, b, r, out});
  return out;
}

// Whether no two of the positions `base[i] + rest[j]` with other `(base[i], j)` are equal, by a
// condition the arrays show in one reading: the offsets increase and span less than the greatest
// common divisor of the bases' differences, so the positions of two unequal bases lie in disjoint
// ranges. The whole slices of a gather along the leading axes, and a single offset, meet it.
bool ranges_disjoint(b_lean_obj_arg base, b_lean_obj_arg rest) {
  const auto b = clamped_naturals(base), r = clamped_naturals(rest);
  for (size_t j = 1; j < r.size(); ++j)
    if (r[j] <= r[j - 1]) return false;
  if (r.size() <= 1) return true;
  const int64_t reach = r.back() - r.front();
  int64_t divisor = 0;
  for (const int64_t p : b) {
    divisor = std::gcd(divisor, p - b.front());
    if (divisor != 0 && divisor <= reach) return false;
  }
  return true;
}

// The plan of the scatters at the positions `base[i] + rest[j]`: a `[2, m]` tensor in binary64 with
// the scattered runs' positions in increasing order and the update run each came from, equal
// positions in update order (a stable sort). A run is the `R` updates of a base where the bases'
// ranges are disjoint (`ranges_disjoint`), so `m` is the number of bases, and else one update, `m`
// the number of positions. It depends on the arrays alone, so it is made once for index data that
// do not change (`resident_derived`).
Tensor scatter_plan(b_lean_obj_arg base, b_lean_obj_arg rest) {
  return resident_derived(base, rest, [&] {
    const auto positions = ranges_disjoint(base, rest) ? upload_naturals(base, kLong)
                                                       : outer_positions(base, rest);
    const auto [sorted, order] = aten<"sort.stable">(positions, true, 0, false);
    return aten<"to.dtype">(
        aten<"cat">({aten<"unsqueeze">(sorted, 0), aten<"unsqueeze">(order, 0)}, 0), kDouble);
  });
}

// A kernel that reads the updates `values` with the C type of `input` needs both of one dtype on
// one device; a raw call with other buffers is an error, not a misread.
void require_companion(const Tensor& input, const Tensor& values, const char* what) {
  require(values.scalar_type() == input.scalar_type() && values.device() == input.device(),
          what);
}

// The flat `input` with update `values[i * R + j]` folded in at position `base[i] + rest[j]` by
// `fold`, IEEE addition in the format or the maximum or minimum of `Context.maximum` and
// `Context.minimum` (`extremum_source`): each position folds from its entry of `input` through its
// updates in the row-major order of `(i, j)`, one rounding per update, the order of
// `Tensor.scatter`, and positions at or past the end are ignored. `plan` is `scatter_plan`'s of the
// arrays: the updates of a position are one segment of its runs, and one thread folds each segment,
// with no atomic operation, so the result does not depend on the device's schedule. A 16-bit
// extremum runs in binary32 (exact, since each result is an operand).
Tensor scatter_outer(const Tensor& input, const Tensor& values, const Tensor& plan,
                     b_lean_obj_arg rest, Fold fold) {
  const auto dtype = input.scalar_type();
  require(native_real(dtype), "LibTorch kernels: a scatter needs a native real input");
  require_companion(input, values,
                    "LibTorch kernels: a scatter's updates need the dtype and device of its input");
  if (fold != Fold::sum && sixteen_bit(dtype))
    return through_binary32(input, [&](const Tensor& x) {
      return scatter_outer(x, aten<"to.dtype">(values, kFloat), plan, rest, fold);
    });
  const int64_t count = input.numel(), entries = values.numel();
  const auto x = aten<"contiguous">(torchlean::reshape(input, {count}));
  auto out = aten<"clone">(x);
  if (count == 0 || entries == 0) return out;
  const auto v = aten<"contiguous">(torchlean::reshape(values, {entries}));
  const auto runs = aten<"contiguous">(plan);
  const int64_t m = runs.size(1);
  // The offsets of a run of more than one update.
  const bool rows = m != entries;
  const auto r = cached_naturals(rest, kLong);
  require(m * (rows ? r.numel() : 1) == entries,
          "LibTorch kernels: a scatter's plan is not its positions'");
  const std::string type = dtype == kFloat ? "float" : "double";
  const auto& source =
      kernel_text_of<12>(static_cast<size_t>(fold) * 4 + format_code(dtype), [&] {
    const bool single = dtype == kFloat;
    const std::string bits = single ? "__float_as_uint" : "(Word)__double_as_longlong";
    const std::string back = single ? "__uint_as_float" : "__longlong_as_double";
    return exact::word_source(dtype,
        (fold == Fold::sum
             ? std::string("#define TL_FOLD wordPlus\n")
             : extremum_source(fold, type) + "__device__ Word TL_FOLD(Word a, Word b) { return " +
                   bits + "(combine(" + back + "(a), " + back + "(b))); }\n") + R"CUDA(
// Thread `(k, j)` folds the updates of offset `j` of the segment of runs that starts at `k`.
extern "C" __global__ void torchlean_kernel(
    const Word* x, const Word* values, const double* positions, const double* order,
    const long long* rest, Word* out, unsigned long long count, unsigned long long m,
    unsigned long long r, unsigned long long offsets) {
  const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m * r) return;
  const unsigned long long k = r == 1 ? t : t / r, j = t - k * r;
  const double at = positions[k];
  if (at >= (double)count || (k > 0 && positions[k - 1] == at)) return;
  const unsigned long long offset = offsets ? (unsigned long long)rest[j] : 0;
  if (offset >= count || (unsigned long long)at + offset >= count) return;
  const unsigned long long p = (unsigned long long)at + offset;
  Word acc = x[p];
  for (unsigned long long i = k; i < m && positions[i] == at; ++i)
    acc = TL_FOLD(acc, values[(unsigned long long)order[i] * r + j]);
  out[p] = acc;
}
)CUDA");
  });
  // A plan of one run for each base with one offset still adds that offset.
  const bool offset = rows || r.numel() == 1;
  const uint64_t length = rows ? static_cast<uint64_t>(r.numel()) : 1;
  std::vector<launch> launches{{static_cast<uint64_t>(m) * length,
      {address(x), address(v), address(runs),
       address(runs) + static_cast<uint64_t>(m) * sizeof(double), address(r),
       reinterpret_cast<uint64_t>(out.mutable_data_ptr()), static_cast<uint64_t>(count),
       static_cast<uint64_t>(m), length, offset ? uint64_t{1} : 0}}};
  enqueue_rows(source, launches, {x, v, runs, r, out});
  return out;
}

// Whether `a` ties `b` entrywise: equal, or both NaN (`Tensor.isExtremumTie`).
Tensor extremum_tie(const Tensor& a, const Tensor& b) {
  return aten<"logical_or">(aten<"eq.Tensor">(a, b),
                            aten<"logical_and">(aten<"isnan">(a), aten<"isnan">(b)));
}

// The pullback of `scatter_extremum_outer(input, values, base, rest)` with output `output` at the
// cotangent `gradient`, `Tensor.scatterExtremumBackward` with the base included: the participants
// of an output entry that tie it (`extremum_tie`), its base entry and the updates landing there,
// share its cotangent evenly, the cotangent divided once by their exact integer count
// (`divide_by_counts`); the others receive +0, and so do updates past the end.
// The counts are integer atomic additions, so the result does not depend on their order.
std::tuple<Tensor, Tensor> scatter_extremum_outer_backward(
    const Tensor& input, const Tensor& values, const Tensor& output, const Tensor& gradient,
    b_lean_obj_arg base, b_lean_obj_arg rest) {
  const int64_t count = input.numel();
  const int64_t entries = outer_count(base, rest);
  const auto x = torchlean::reshape(input, {count});
  const auto y = torchlean::reshape(output, {count});
  const auto g = torchlean::reshape(gradient, {count});
  const auto updates = torchlean::reshape(values, {entries});
  const auto base_tie = extremum_tie(x, y);
  if (count == 0 || entries == 0) {
    const auto share = aten<"div.Tensor">(g, aten<"to.dtype">(base_tie, x.scalar_type()));
    return {aten<"where.self">(base_tie, share, aten<"zeros_like">(share)),
            aten<"zeros">({entries}, options(x))};
  }
  const auto positions = outer_positions(base, rest);
  const auto update_tie =
      aten<"logical_and">(extremum_tie(updates, gather_at(y, positions)),
                          aten<"lt.Tensor">(positions, scalar_for(positions, count)));
  auto counts = aten<"zeros">({count + 1}, options(x).dtype(kLong));
  aten<"scatter_add_">(counts, 0, aten<"minimum">(positions, scalar_for(positions, count)),
                       aten<"to.dtype">(update_tie, kLong));
  const auto total =
      add(aten<"narrow">(counts, 0, 0, count), aten<"to.dtype">(base_tie, kLong));
  // A count is at most `entries + 1` (`count_bound` reads the largest from `2^29` entries on).
  const auto share = divide_by_counts(
      g, total, count_bound(total, static_cast<uint64_t>(entries) + 1, x.scalar_type(),
                            "scatter extremum pullback: a count bound read"));
  const auto shared = gather_at(share, positions);
  return {aten<"where.self">(base_tie, share, aten<"zeros_like">(share)),
          aten<"where.self">(update_tie, shared, aten<"zeros_like">(shared))};
}

// Mutate only freshly allocated spectra, never a borrowed Lean buffer.
void real_endpoints(Tensor& spectrum, int64_t length, int64_t axis) {
  const auto imaginary = aten<"imag">(spectrum);
  aten<"zero_">(aten<"select.int">(imaginary, axis, 0));
  if (length % 2 == 0) aten<"zero_">(aten<"select.int">(imaginary, axis, length / 2));
}

Tensor inverse_real_fft(b_lean_obj_arg input, uint32_t batch, uint32_t n, bool normalized) {
  require(n > 0, "irfft1dPacked: length must be positive");
  auto packed = checked(input, {batch, n / 2 + 1, 2});
  element_count({batch, n});
  if (batch == 0) return aten<"empty.memory_format">({0}, options(packed));
  // ATen's complex transform has no bfloat16 and, in binary16, only lengths a power of two on
  // CUDA and none on the CPU, so a 16-bit spectrum is transformed in binary32.
  return through_binary32(packed, [&](const Tensor& parts) {
    auto spectrum = aten<"clone">(aten<"view_as_complex">(aten<"contiguous">(parts)));
    real_endpoints(spectrum, n, 1);
    // Explicit n distinguishes odd/even lengths with the same half-spectrum shape.
    // The unnormalized transform avoids scaling large spectra up or tiny outputs down.
    // fft_irfft(spectrum, n, 1, norm) with norm "backward" or "forward", whose `str? norm` the
    // stable dispatcher cannot pass: on a spectrum of n / 2 + 1 entries it is _fft_c2r with
    // normalization 2 (divide by n) or 0 (none).
    return aten<"_fft_c2r">(spectrum, {1}, normalized ? 2 : 0, n);
  });
}

// Evaluate h[t] = a[t] h[t-1] + b[t] left to right with one rounded product and one rounded sum
// per step, the order of TorchLean.StateSpace.scanStates and of its adjoint recurrence.
Tensor affine_scan(const Tensor& a, const Tensor& b, const Tensor& initial) {
  const int64_t steps = b.size(0);
  if (steps == 0 || b.size(1) == 0) return aten<"empty_like">(b);
  auto result = aten<"empty_like">(b);
  auto state = initial;
  for (int64_t t = 0; t < steps; ++t) {
    state = add(aten<"mul.Tensor">(aten<"select.int">(a, 0, t), state),
                aten<"select.int">(b, 0, t));
    aten<"copy_">(aten<"select.int">(result, 0, t), state);
  }
  return result;
}

// The layout of a scan coefficient, the constructor index of `LibTorch.Buffer.ScanCoefficients`:
// one per channel, used at every step, or one row per step.
enum class ScanCoefficients : uint8_t { shared = 0, per_step = 1 };

ScanCoefficients scan_coefficients(uint8_t layout) {
  TORCHLEAN_CHECK(layout <= 1, "selectiveScan: unknown coefficient layout");
  return static_cast<ScanCoefficients>(layout);
}

struct ScanInputs {
  Tensor a;
  Tensor b;
  Tensor x;
  Tensor initial;
  ScanCoefficients layout_a;
  ScanCoefficients layout_b;
};

// A coefficient in `layout`, as a `steps × state` matrix: a shared one expanded over the steps.
Tensor scan_coefficient(b_lean_obj_arg object, uint32_t steps, uint32_t state,
                        ScanCoefficients layout) {
  if (layout == ScanCoefficients::per_step) return checked(object, {steps, state});
  return aten<"expand">(aten<"unsqueeze">(checked(object, {state}), 0), {steps, state});
}

ScanInputs scan_inputs(b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg x,
                       b_lean_obj_arg initial, uint32_t steps, uint32_t state, uint8_t layout_a,
                       uint8_t layout_b) {
  const auto shape_a = scan_coefficients(layout_a);
  const auto shape_b = scan_coefficients(layout_b);
  return {scan_coefficient(a, steps, state, shape_a), scan_coefficient(b, steps, state, shape_b),
          checked(x, {steps, state}), checked(initial, {state}), shape_a, shape_b};
}

// The gradient of a coefficient in `layout` from its `steps × state` contributions: a shared
// coefficient adds them from +0 in increasing t, the order of
// TorchLean.Tensor.scanCoefficientBackward.
Tensor scan_coefficient_gradient(const Tensor& contributions, ScanCoefficients layout) {
  return layout == ScanCoefficients::shared ? ordered_columns(contributions) : contributions;
}

// The gradients of `a` (bit 0 of `need`), `b` (bit 1), `x` (bit 2) and the initial state (bit 3);
// an unrequested one is an empty buffer.
lean_obj_res scan_backward(const ScanInputs& inputs, const Tensor& output,
                           const Tensor& dy, uint32_t need) {
  const int64_t steps = inputs.x.size(0);
  const int64_t state = inputs.x.size(1);
  const auto wanted = [&](uint32_t bit, auto&& make) {
    return (need & bit) ? make() : no_entries(inputs.x);
  };
  if (steps == 0 || state == 0) {
    auto zeros = [&](ScanCoefficients layout) {
      return layout == ScanCoefficients::shared
                 ? aten<"zeros">({state}, options(inputs.x))
                 : aten<"zeros">({steps, state}, options(inputs.x));
    };
    return product(wanted(1u, [&] { return zeros(inputs.layout_a); }),
                   wanted(2u, [&] { return zeros(inputs.layout_b); }),
                   wanted(4u, [&] { return aten<"zeros_like">(inputs.x); }),
                   wanted(8u, [&] { return aten<"zeros_like">(inputs.initial); }));
  }
  // Reverse recurrence: g[t] = dy[t] + a[t+1] * g[t+1].
  // The final step adds (+0) * (-0) = -0, the identity of rounded addition, so g[T-1] = dy[T-1]
  // exactly as in StateSpace.scanAdjoints, without reading a coefficient beyond the sequence.
  auto shifted = aten<"cat">(
      {aten<"narrow">(inputs.a, 0, 1, steps - 1),
       aten<"zeros">({1, state}, options(inputs.a))}, 0);
  auto g = aten<"flip">(affine_scan(aten<"flip">(shifted, {0}), aten<"flip">(dy, {0}),
                                    full_like(inputs.initial, -0.0)), {0});
  return product(
      wanted(1u, [&] {
        auto previous = aten<"cat">(
            {aten<"unsqueeze">(inputs.initial, 0), aten<"narrow">(output, 0, 0, steps - 1)}, 0);
        return scan_coefficient_gradient(aten<"mul.Tensor">(g, previous), inputs.layout_a);
      }),
      wanted(2u, [&] {
        return scan_coefficient_gradient(aten<"mul.Tensor">(g, inputs.x), inputs.layout_b);
      }),
      wanted(4u, [&] { return aten<"mul.Tensor">(g, inputs.b); }),
      wanted(8u, [&] {
        return aten<"mul.Tensor">(aten<"select.int">(g, 0, 0), aten<"select.int">(inputs.a, 0, 0));
      }));
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_max_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_max_by_row, input, rows, cols);
  return invoke([&] {
    auto x = checked(input, {rows, cols});
    return box(rows == 0 || cols == 0 ? aten<"zeros">({rows}, options(x))
                                     : exact::extremum(x, rows, cols, 1, true,
                                                       exact::Nans::ignore));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_argmax_mask_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_argmax_mask_by_row, input, rows, cols);
  return invoke([&] {
    const auto x = checked(input, {rows, cols});
    auto mask = aten<"zeros_like">(x);
    if (rows != 0 && cols != 0) {
      // scatter_.src with ones, as scatter_.value with 1 (see log_normalizer).
      const auto pivot = aten<"argmax">(x, 1, true);
      aten<"scatter_.src">(mask, 1, pivot, aten<"ones">(pivot.sizes(), options(x)));
    }
    return box(std::move(mask));
  });
}

// The C type `Key` of `order_keys` of `dtype`, 64 bits for binary64 and else 32.
static std::string key_type(ScalarType dtype) {
  return std::string("typedef ") + (dtype == kDouble ? "long long" : "int") + " Key;";
}

// Integers in the order of the entries of `x`: below, equal and above as the entries are, both zeros
// equal, and every NaN, whatever its sign, equal to the others and above every number, or below
// every number without `nan_above`. They are the entry's magnitude bits with its sign, 32-bit
// integers for the formats of up to 32 bits and 64-bit ones for binary64, so a stable sort of them
// sorts the entries as `Tensor.sort` orders them, in one sort. The launch does not wait.
static Tensor order_keys(const Tensor& x, bool nan_above) {
  const auto dtype = x.scalar_type();
  require(native_real(dtype), "LibTorch kernels: a sort needs a native real input");
  const auto input = aten<"contiguous">(x);
  const bool wide = dtype == kDouble;
  auto keys = aten<"empty.memory_format">(input.sizes(), options(input).dtype(wide ? kLong : kInt));
  const auto n = static_cast<uint64_t>(input.numel());
  if (n == 0) return keys;
  const auto& source = kernel_text_of<4>(format_code(dtype), [&] {
    return exact::word_source(dtype, key_type(dtype) + R"CUDA(
extern "C" __global__ void torchlean_kernel(const Word* x, Key* keys, unsigned long long nanAbove,
                                            unsigned long long n) {
  const unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  // The largest magnitude bits, above the infinity's, are a NaN's.
  const Key top = (Key)((1ULL << (TL_E + TL_F)) - 1);
  const Key infinity = (Key)(((1ULL << TL_E) - 1) << TL_F);
  const Key magnitude = (Key)x[k] & top;
  const bool negative = (x[k] >> (TL_E + TL_F)) & 1;
  keys[k] = magnitude > infinity ? (nanAbove ? top : -top) : negative ? -magnitude : magnitude;
}
)CUDA");
  });
  std::vector<launch> launches{{n, {address(input), reinterpret_cast<uint64_t>(keys.mutable_data_ptr()),
                                    nan_above ? uint64_t{1} : 0, n}}};
  enqueue_rows(source, launches, {input, keys});
  return keys;
}

// One for the entries of each row that fewer than k entries of the row beat, zero elsewhere
// (`MoE.isKept`): x_j ranks above x_i when x_j > x_i, or when x_i is NaN and x_j is not
// (`MoE.above`), and entry j beats entry i when x_j ranks above x_i, or when neither ranks above
// the other and j < i. That keeps min(k, cols) entries, NaN last. The order of "beats" is the
// stable descending sort of the entries' keys with every NaN below every number (`order_keys`), so
// the entries the mask keeps are the first k of that sort: one sort per row, O(cols log cols), in
// place of the cols^2 comparisons of each entry with every other. Replayable: device operations
// only, as `argmax_mask_by_row`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_top_k_mask_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols, uint32_t k) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_top_k_mask_by_row, input, rows, cols, k);
  return invoke([&] {
    auto x = checked(input, {rows, cols});
    auto mask = aten<"zeros_like">(x);
    const int64_t kept = std::min<int64_t>(k, cols);
    if (rows == 0 || kept == 0) return box(std::move(mask));
    const auto order = aten<"sort.stable">(order_keys(x, false), true, 1, true);
    const auto first = aten<"slice.Tensor">(std::get<1>(order), 1, 0, kept, 1);
    // scatter_.src with ones, as scatter_.value with 1 (see log_normalizer).
    aten<"scatter_.src">(mask, 1, first, aten<"ones">(first.sizes(), options(x)));
    return box(std::move(mask));
  });
}

// The entries of the contiguous `[outer, n, inner]` input that the first `k` positions along the
// middle axis of a stable sort of its keys name, and those positions in binary64, exact below 2^53:
// `keys` and `order` are the sort's of `order_keys`. A number other than a zero is its key's bits, so
// only a zero, whose sign the key does not hold, and a NaN are read from the input.
static std::tuple<Tensor, Tensor> sorted_entries(const Tensor& input, const Tensor& keys,
                                                 const Tensor& order, int64_t k) {
  const auto dtype = input.scalar_type();
  const int64_t outer = input.size(0), n = input.size(1), inner = input.size(2);
  auto values = aten<"empty.memory_format">({outer, k, inner}, options(input));
  auto indices = aten<"empty.memory_format">({outer, k, inner}, options(input).dtype(kDouble));
  const auto entries = static_cast<uint64_t>(values.numel());
  if (entries == 0) return {values, indices};
  const auto from = aten<"contiguous">(keys), at = aten<"contiguous">(order);
  const auto& source = kernel_text_of<4>(format_code(dtype), [&] {
    return exact::word_source(dtype, key_type(dtype) + R"CUDA(
extern "C" __global__ void torchlean_kernel(const Word* x, const Key* keys, const long long* order,
                                            Word* values, double* indices, unsigned long long n,
                                            unsigned long long k, unsigned long long inner,
                                            unsigned long long entries) {
  const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= entries) return;
  const unsigned long long row = t / inner, i = t - row * inner, o = row / k, j = row - o * k;
  const unsigned long long from = (o * n + j) * inner + i;
  const Key top = (Key)((1ULL << (TL_E + TL_F)) - 1), key = keys[from];
  const Key magnitude = key < 0 ? -key : key;
  const long long p = order[from];
  indices[t] = (double)p;
  values[t] = key == 0 || magnitude == top
                  ? x[(o * n + (unsigned long long)p) * inner + i]
                  : (Word)((unsigned long long)magnitude |
                           (key < 0 ? 1ULL << (TL_E + TL_F) : 0ULL));
}
)CUDA");
  });
  std::vector<launch> launches{{entries,
      {address(input), address(from), address(at),
       reinterpret_cast<uint64_t>(values.mutable_data_ptr()),
       reinterpret_cast<uint64_t>(indices.mutable_data_ptr()), static_cast<uint64_t>(n),
       static_cast<uint64_t>(k), static_cast<uint64_t>(inner), entries}}};
  enqueue_rows(source, launches, {input, from, at, values, indices});
  return {values, indices};
}

// `LibTorch.Buffer.sortAxis`: the first `k` positions of the stable sort of the `(outer, n, inner)`
// fibers of the input along the middle axis in `Tensor.sort`'s order: ascending, the entries that
// equal themselves increasing and then the NaNs, or descending, the NaNs and then the decreasing
// entries, equal entries (`-0` and `0` among them) and NaNs in index order: ATen's stable sort of the
// entries' integer keys (`order_keys`), then the entries and indices of those positions
// (`sorted_entries`). Replayable: device operations only.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_sort_axis(
    b_lean_obj_arg input, uint32_t outer, uint32_t n, uint32_t inner, uint32_t k,
    uint8_t descending) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_sort_axis, input, outer, n, inner, k, descending);
  return invoke([&] {
    require(k <= n, "sortAxis: more positions than the axis has");
    const auto x = aten<"contiguous">(checked(input, {outer, n, inner}));
    const auto [keys, order] = aten<"sort.stable">(order_keys(x, true), true, 1, descending != 0);
    auto [values, indices] = sorted_entries(x, keys, order, k);
    return product(std::move(values), std::move(indices));
  });
}

// `LibTorch.Buffer.sortAxisBackward`: zeros of the `(outer, n, inner)` layout with each entry of the
// `(outer, k, inner)` cotangent at the index along the middle axis that `sort_axis` returned for it
// (`order`, in binary64, distinct along each fiber), a copy. Replayable: device operations only.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_sort_axis_bwd(
    b_lean_obj_arg gradient, b_lean_obj_arg order, uint32_t outer, uint32_t k, uint32_t inner,
    uint32_t n) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_sort_axis_bwd, gradient, order, outer, k, inner, n);
  return invoke([&] {
    require(k <= n, "sortAxisBackward: more kept entries than the axis has");
    const auto g = checked(gradient, {outer, k, inner});
    const auto positions = aten<"to.dtype">(checked(order, {outer, k, inner}), kLong);
    auto result = aten<"zeros">({static_cast<int64_t>(outer), n, inner}, options(g));
    if (g.numel() != 0) aten<"scatter_.src">(result, 1, positions, g);
    return box(std::move(result));
  });
}

// The maximum (`largest`) or minimum of a `(outer, extent, inner)` view of the input along its
// middle axis, `Tensor.reduce .max` / `.min` in every order: the IEEE 754-2019 `maximum` and
// `minimum` are associative and commutative, so the fold is any order's. A NaN propagates; at a
// zero result the maximum is `0` when the fiber holds a `0`, the minimum `-0` when it holds a
// `-0` (`exact::extremum`, one launch for each level of parts). As an `[outer, inner]` tensor.
static Tensor extremum_along(const Tensor& x, bool largest) {
  return torchlean::reshape(
      exact::extremum(x, static_cast<uint64_t>(x.size(0)), static_cast<uint64_t>(x.size(1)),
                      static_cast<uint64_t>(x.size(2)), largest, exact::Nans::propagate),
      {x.size(0), x.size(2)});
}

static Tensor extremum_view(b_lean_obj_arg input, uint32_t outer, uint32_t extent,
                            uint32_t inner) {
  const auto x = checked(input, {outer, extent, inner});
  require(extent != 0, "extremumAxis: the reduced axis must be nonempty");
  return x;
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_extremum_axis(
    b_lean_obj_arg input, uint32_t outer, uint32_t extent, uint32_t inner, uint8_t largest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_extremum_axis, input, outer, extent, inner,
                       largest);
  return invoke([&] {
    return box(torchlean::reshape(extremum_along(extremum_view(input, outer, extent, inner),
                                              largest != 0),
                               {static_cast<int64_t>(outer) * inner}));
  });
}

// The pullback of `extremum_axis`, `Tensor.reduceBackward` at `.max` / `.min`: each output's
// cotangent divided once by the number of entries of its fiber equal to the extremum
// (`isExtremumTie`: `==`, or both NaN) goes to each of them, and zero to the others.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_extremum_axis_bwd(
    b_lean_obj_arg input, b_lean_obj_arg gradient, uint32_t outer, uint32_t extent,
    uint32_t inner, uint8_t largest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_extremum_axis_bwd, input, gradient, outer, extent,
                       inner, largest);
  return invoke([&] {
    const auto x = extremum_view(input, outer, extent, inner);
    const auto g = aten<"unsqueeze">(checked(gradient, {outer, inner}), 1);
    const auto y = aten<"unsqueeze">(extremum_along(x, largest != 0), 1);
    const auto tie = aten<"logical_or">(
        aten<"eq.Tensor">(x, y), aten<"logical_and">(aten<"isnan">(x), aten<"isnan">(y)));
    const auto count = aten<"sum.dim_IntList">(aten<"to.dtype">(tie, kLong), {1}, true);
    // A count is at most `extent` (`count_bound` reads the largest from `2^29` on).
    const auto share = divide_by_counts(
        g, count,
        count_bound(count, extent, x.scalar_type(), "extremum pullback: a count bound read"));
    return box(torchlean::reshape(where(tie, share, scalar_for(x, 0.0)),
                               {static_cast<int64_t>(outer) * extent * inner}));
  });
}

// The hard-masked softmax of each row of the `[rows, cols]` scores, where the mask holds
// `period * cols` entries for a `period` dividing `rows` and row `r` reads mask row `r % period`:
// `period = rows` for a mask of every row, the rows of one matrix for a mask that every matrix of a
// batch shares. The steps are a `-inf` at every blocked score, `+0` on a row the mask allows
// nowhere, ATen's softmax, and `+0` at every blocked entry and on every such row. Only the mask
// determines whether a row is empty; allowed nonfinite scores keep their softmax arithmetic. A mask
// of the scores' dtype takes its word steps in two kernels around ATen's softmax
// (`exact::masked_rows`), which select what the `masked_fill` steps select, so the results are
// theirs.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_hard_masked_softmax_by_row(
    b_lean_obj_arg scores, b_lean_obj_arg mask, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_hard_masked_softmax_by_row, scores, mask, rows, cols);
  return invoke([&] {
    const auto x = checked(scores, {rows, cols});
    const auto entries = static_cast<uint64_t>(tensor(mask).numel());
    const uint64_t period = cols == 0 ? rows : entries / cols;
    require(period != 0 ? uint64_t{rows} % period == 0 && period * cols == entries : rows == 0,
            "maskedSoftmaxByRow: the mask must hold a number of rows that divides the rows");
    const auto m = checked(mask, {static_cast<uint32_t>(period), cols});
    if (rows == 0 || cols == 0) return box(aten<"empty_like">(x));
    const auto dtype = x.scalar_type();
    if (m.scalar_type() == dtype &&
        (dtype == kFloat || dtype == kDouble || dtype == kHalf || dtype == kBFloat16)) {
      auto probabilities =
          aten<"softmax.int">(exact::masked_rows(x, m, nullptr, rows, cols, period), 1);
      return box(exact::masked_rows(x, m, &probabilities, rows, cols, period));
    }
    // The rows as `[rows / period, period, cols]` matrices, over which the mask broadcasts.
    const auto view = torchlean::reshape(
        x, {static_cast<int64_t>(rows / period), static_cast<int64_t>(period), cols});
    const auto allowed = aten<"ne.Tensor">(m, scalar_for(m, std::int64_t{0}));
    const auto masked = aten<"masked_fill.Tensor">(view, aten<"logical_not">(allowed),
                                                   scalar_for(view, kNegativeInfinity));
    const auto empty = aten<"logical_not">(aten<"any.dim">(allowed, 1, true));
    const auto probabilities = aten<"softmax.int">(
        aten<"masked_fill.Tensor">(masked, empty, scalar_for(masked, std::int64_t{0})), 2);
    return box(torchlean::reshape(
        aten<"masked_fill.Tensor">(probabilities,
                                   aten<"logical_or">(aten<"logical_not">(allowed), empty),
                                   scalar_for(probabilities, std::int64_t{0})),
        {rows, cols}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_concat1d(
    b_lean_obj_arg first, b_lean_obj_arg second, uint32_t n, uint32_t m) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_concat1d, first, second, n, m);
  return invoke([&] {
    auto* a = torchlean_cuda_buffer_unbox(first);
    auto* b = torchlean_cuda_buffer_unbox(second);
    if (a->format || b->format) {
      require(same_format(a->format, b->format) && a->width == b->width && a->tensor &&
                b->tensor && a->size == n && b->size == m,
              "concat: incompatible encoded buffers");
      on(*a->tensor);
      on(*b->tensor);
      return encoded(aten<"cat">({*a->tensor, *b->tensor}), a->format, a->width);
    }
    return box(aten<"cat">({checked(first, {n}), checked(second, {m})}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_slice1d(
    b_lean_obj_arg input, uint32_t n, uint32_t start, uint32_t length) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_slice1d, input, n, start, length);
  return invoke([&] {
    auto* buffer = torchlean_cuda_buffer_unbox(input);
    if (buffer->format) {
      require(buffer->tensor && buffer->size == n && start <= n && length <= n - start,
                "slice: invalid encoded buffer or extent");
      return encoded(aten<"clone">(aten<"narrow">(*buffer->tensor, 0,
                                                  static_cast<int64_t>(start * buffer->width),
                                                  static_cast<int64_t>(length * buffer->width))),
                     buffer->format, buffer->width);
    }
    auto x = checked(input, {n});
    require(start <= n && length <= n - start, "slice1d: slice out of bounds");
    return box(aten<"clone">(aten<"narrow">(x, 0, start, length)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_div_count(
    b_lean_obj_arg input, uint64_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_div_count, input, count);
  return invoke([&] { return box(divide_by_count(tensor(input), count)); });
}

// The normalization row kernels: one generated kernel normalizes every row of a batch, group,
// instance or layer normalization, one block of `thread_lanes` threads a row. A thread folds the
// row's entries `threadIdx.x, threadIdx.x + thread_lanes, ...` in that order and the block adds
// the threads' partial results in a fixed tree, so a row's sums have one order on every run and
// every device: the kernels are deterministic and a replay captures them. Their order is not
// ATen's, which is implementation-defined too; every other operation is the IEEE operation of
// ATen's composite of the same normalization, in the same dtype, without contraction
// (`--fmad=false`).

// The block reductions of the row kernels, for blocks of a power-of-two width, in one fixed tree
// (`block_reduce`, with the combiner `f`): the sum of the threads' values and their largest
// (`larger`, which the kernels also call per thread), with a NaN skipped (`skip`) or kept. Every
// thread of the block calls them.
static constexpr char normalization_reductions[] = R"CUDA(
template <typename T, typename F> __device__ T block_reduce(T v, T* shared, F f) {
  shared[threadIdx.x] = v;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] = f(shared[threadIdx.x], shared[threadIdx.x + s]);
    __syncthreads();
  }
  const T result = shared[0];
  __syncthreads();
  return result;
}
template <typename T> __device__ T larger(T a, T b, bool skip) {
  if (skip) return b > a ? b : a;
  return a != a ? a : (b != b || b > a ? b : a);
}
struct Sum {
  template <typename T> __device__ T operator()(T a, T b) const { return a + b; }
};
struct Larger {
  bool skip;
  template <typename T> __device__ T operator()(T a, T b) const { return larger(a, b, skip); }
};
template <typename T> __device__ T block_sum(T v, T* shared) {
  return block_reduce(v, shared, Sum{});
}
template <typename T> __device__ T block_max(T v, T* shared, bool skip) {
  return block_reduce(v, shared, Larger{skip});
}
)CUDA";

// The bits of a binary64 kernel argument.
static uint64_t double_bits(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

// The pass of `batchNormNode` (`TorchLean.NN.LibTorch.Kernel`) on every channel `c` of an
// `(outer, channels, inner)` view of `input`, whose row is its `outer * inner` entries at `c`, in
// `input`'s dtype: the mean `m` of the row (its sum divided once by the count), the centered row
// `x - m`, its scale `maximum(largest magnitude, root[c])` with NaNs skipped in the magnitudes,
// the scaled row `(x - m) / scale`, the mean `q` of its squares, the standard deviation
// `std = sqrt(q + epsilon / scale / scale)` for `epsilon` rounded to the dtype and the normalized
// row `scaled / std`. Returns the flag of each row (NaN where a centered entry is not finite, else
// zero), the normalized input in `input`'s layout, `1 / std` and the scale. The rescaled steps of
// a flagged row are `exact::rescaled`'s. The two row sums accumulate in `A` and are rounded to the
// dtype once, as the pullback's do.
static std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_rows(
    const Tensor& input, const Tensor& root, uint32_t outer, uint32_t channels, uint32_t inner,
    double epsilon) {
  const auto x = aten<"contiguous">(input);
  const auto r = aten<"contiguous">(root);
  const auto xhat = aten<"empty_like">(x);
  const auto flag = aten<"empty_like">(r);
  const auto inverse = aten<"empty_like">(r);
  const auto scale = aten<"empty_like">(r);
  const size_t source_key = static_cast<size_t>(x.scalar_type());
  const auto& source = kernel_text_of<32>(source_key, [&]() -> std::string {
    return kernel_scalars(x.scalar_type()) + normalization_reductions +
      R"CUDA(
extern "C" __global__ void torchlean_kernel(const S* x, const S* root, S* xhat, S* flag,
    S* inverse, S* scale_out, unsigned long long epsilon_bits, unsigned long long outer, unsigned long long channels, unsigned long long inner) {
  __shared__ C shared[256];
  __shared__ A sums[256];
  const unsigned long long c = blockIdx.x, n = outer * inner, lanes = blockDim.x;
  const auto at = [&](unsigned long long j) {
    return (j / inner * channels + c) * inner + j % inner;
  };
  A sum = 0;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) sum = sum + (A)load(x[at(j)]);
  const C mean = count_quotient(R((C)block_sum(sum, sums)), (double)n);
  C largest = -__int_as_float(0x7f800000);
  bool infinite = false;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C centered = R(load(x[at(j)]) - mean);
    infinite = infinite || !isfinite(centered);
    const C magnitude = fabs(centered);
    if (magnitude > largest) largest = magnitude;
  }
  largest = block_max(largest, shared, true);
  const bool flagged = __syncthreads_or(infinite);
  const C r = load(root[c]);
  const C scale = r != r ? r : (largest > r ? largest : r);
  A squares = 0;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C scaled = R(R(load(x[at(j)]) - mean) / scale);
    squares = squares + (A)R(scaled * scaled);
  }
  const C mean_square = count_quotient(R((C)block_sum(squares, sums)), (double)n);
  const C epsilon = (C)__longlong_as_double((long long)epsilon_bits);
  const C stabilizer = R(R(epsilon / scale) / scale);
  const C deviation = R(sqrt(R(mean_square + stabilizer)));
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C scaled = R(R(load(x[at(j)]) - mean) / scale);
    xhat[at(j)] = store(R(scaled / deviation));
  }
  if (threadIdx.x == 0) {
    flag[c] = store(flagged ? (C)__int_as_float(0x7fc00000) : (C)0);
    inverse[c] = store(R((C)1 / deviation));
    scale_out[c] = store(scale);
  }
}
)CUDA";
  });
  std::vector<launch> launches{
      {static_cast<uint64_t>(channels) * thread_lanes,
       {address(x), address(r), address(xhat), address(flag), address(inverse), address(scale),
        double_bits(rounded(epsilon, x.scalar_type())), outer, channels, inner}}};
  enqueue_rows(source, launches, {x, r, xhat, flag, inverse, scale});
  return {flag, xhat, inverse, scale};
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_batch_norm_rows(
    b_lean_obj_arg input, b_lean_obj_arg root, uint32_t outer, uint32_t channels, uint32_t inner,
    double epsilon) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_batch_norm_rows, input, root, outer, channels, inner,
                       epsilon);
  return invoke([&] {
    require(channels > 0 && outer > 0 && inner > 0,
            "batchNormRows: every extent must be positive");
    require(channels < (uint32_t{1} << 31), "batchNormRows: too many channels for one launch");
    const auto x = checked(input, {outer, channels, inner});
    const auto r = checked(root, {channels});
    require(native_real(x.scalar_type()) && r.scalar_type() == x.scalar_type(),
            "batchNormRows: the input and the root must share a native dtype");
    auto [flag, xhat, inverse, scale] = batch_norm_rows(x, r, outer, channels, inner, epsilon);
    return product(std::move(flag), torchlean::reshape(xhat, {static_cast<int64_t>(outer) *
                                                           channels * inner}),
                   std::move(inverse), std::move(scale));
  });
}

// The pullback of `batch_norm_rows`'s normalization, `BatchNorm.normalizedBackward` with the scale
// and the bias: for each channel `c` with cotangent `dy` on its row and the row's normalized input
// `xhat`, `dbeta = sum dy`, `dgamma = sum (dy * xhat)`, and with `d = dy * gamma[c]` and the row
// means `m1` of `d` and `m2` of `d * xhat` (sums divided once by the count),
// `dx = invstd[c] * ((d - m1) - xhat * m2)`, in the dtype, in one kernel. The four sums accumulate
// in `A`, each addition rounded to `A` in the kernel's fixed order (strided partial sums, then the
// tree), and are rounded to the dtype once, so in binary32 a long row's partial sums keep 29 more
// bits than binary32 sums before `d - m1` and `xhat * m2` cancel; they are not exact sums.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_batch_norm_rows_bwd(
    b_lean_obj_arg dout, b_lean_obj_arg normalized, b_lean_obj_arg gamma, b_lean_obj_arg invstd,
    uint32_t outer, uint32_t channels, uint32_t inner) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_batch_norm_rows_bwd, dout, normalized, gamma,
                       invstd, outer, channels, inner);
  return invoke([&] {
    require(channels > 0 && outer > 0 && inner > 0,
            "batchNormRowsBwd: every extent must be positive");
    require(channels < (uint32_t{1} << 31), "batchNormRowsBwd: too many channels for one launch");
    const auto dy = aten<"contiguous">(checked(dout, {outer, channels, inner}));
    const auto xhat = aten<"contiguous">(checked(normalized, {outer, channels, inner}));
    const auto weight = aten<"contiguous">(checked(gamma, {channels}));
    const auto inverse = aten<"contiguous">(checked(invstd, {channels}));
    const auto dtype = dy.scalar_type();
    require(native_real(dtype) && xhat.scalar_type() == dtype && weight.scalar_type() == dtype &&
                inverse.scalar_type() == dtype,
            "batchNormRowsBwd: the buffers must share a native dtype");
    const auto dx = aten<"empty_like">(dy);
    const auto dgamma = aten<"empty_like">(weight);
    const auto dbeta = aten<"empty_like">(weight);
    const auto& source = kernel_text_of<32>(static_cast<size_t>(dtype), [&]() -> std::string {
      return kernel_scalars(dtype) + normalization_reductions + R"CUDA(
extern "C" __global__ void torchlean_kernel(const S* dy, const S* xhat, const S* gamma,
    const S* invstd, S* dx, S* dgamma, S* dbeta, unsigned long long outer,
    unsigned long long channels, unsigned long long inner) {
  __shared__ A shared[256];
  const unsigned long long c = blockIdx.x, n = outer * inner, lanes = blockDim.x;
  const auto at = [&](unsigned long long j) {
    return (j / inner * channels + c) * inner + j % inner;
  };
  const C g = load(gamma[c]);
  A bias = 0, scale = 0, first = 0, second = 0;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C d = load(dy[at(j)]), h = load(xhat[at(j)]);
    const C weighted = R(d * g);
    bias = bias + (A)d;
    scale = scale + (A)R(d * h);
    first = first + (A)weighted;
    second = second + (A)R(weighted * h);
  }
  const C sum_dy = R((C)block_sum(bias, shared));
  const C sum_dyh = R((C)block_sum(scale, shared));
  const C m1 = count_quotient(R((C)block_sum(first, shared)), (double)n);
  const C m2 = count_quotient(R((C)block_sum(second, shared)), (double)n);
  const C inverse = load(invstd[c]);
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C h = load(xhat[at(j)]);
    const C weighted = R(load(dy[at(j)]) * g);
    dx[at(j)] = store(R(inverse * R(R(weighted - m1) - R(h * m2))));
  }
  if (threadIdx.x == 0) {
    dgamma[c] = store(sum_dyh);
    dbeta[c] = store(sum_dy);
  }
}
)CUDA";
    });
    std::vector<launch> launches{
        {static_cast<uint64_t>(channels) * thread_lanes,
         {address(dy), address(xhat), address(weight), address(inverse), address(dx),
          address(dgamma), address(dbeta), outer, channels, inner}}};
    enqueue_rows(source, launches, {dy, xhat, weight, inverse, dx, dgamma, dbeta});
    return product(torchlean::reshape(dx, {static_cast<int64_t>(outer) * channels * inner}),
                   dgamma, dbeta);
  });
}

// The first or the rescaled pass of the layer normalization (`layer_norm_fwd`) on every row of
// the `(rows, cols)` matrix `x`, in binary64, in one kernel: with `input = x / p` (`p = 1` in the
// first pass), the centered row `input - sum / cols`, its scale `maximum(amax |centered|, root)`
// for `root = sqrt |epsilon| / p` (NaNs kept), `scaled = centered / scale`, the deviation
// `scaled - sum scaled / cols`, the variance `sum deviation^2 / cols + stabilizer`, with the
// stabilizer `epsilon / scale / scale`, or with `rescaled` `copysign((root / scale)^2, epsilon)`,
// and `std = sqrt variance`. Returns the scale, `scaled / std` in `out` (binary32 or binary64)
// and `1 / std`, the first and last as `(rows, 1)` binary64 columns.
static std::tuple<Tensor, Tensor, Tensor> layer_norm_rows(const Tensor& input, ScalarType out,
                                                          uint32_t rows, uint32_t cols,
                                                          double epsilon, double p,
                                                          bool rescaled) {
  require(rows < (uint32_t{1} << 31), "layerNormFwd: too many rows for one launch");
  const auto x = aten<"contiguous">(input);
  const auto in = x.scalar_type();
  require(in == kFloat || in == kDouble, "layerNormFwd: binary32 or binary64 rows expected");
  const auto column = options(x).dtype(kDouble);
  const auto scale = aten<"empty.memory_format">({rows, 1}, column);
  const auto reciprocal = aten<"empty.memory_format">({rows, 1}, column);
  const auto normalized = aten<"empty.memory_format">({rows, cols}, options(x).dtype(out));
  const size_t source_key = (in == kFloat ? 0 : 2) + (out == kFloat ? 0 : 1);
  const auto& source = kernel_text_of<4>(source_key, [&]() -> std::string {
    return std::string("typedef ") + (in == kFloat ? "float" : "double") +
      " IN;\ntypedef " + (out == kFloat ? "float" : "double") + " OUT;\n" +
      normalization_reductions + R"CUDA(
extern "C" __global__ void torchlean_kernel(const IN* x, OUT* normalized, double* scale_out,
    double* reciprocal_out, unsigned long long epsilon_bits, unsigned long long p_bits,
    unsigned long long rescaled, unsigned long long cols) {
  __shared__ double shared[256];
  const unsigned long long row = blockIdx.x, lanes = blockDim.x;
  const IN* xs = x + row * cols;
  OUT* ys = normalized + row * cols;
  const double epsilon = __longlong_as_double((long long)epsilon_bits);
  const double p = __longlong_as_double((long long)p_bits), count = (double)cols;
  const auto value = [&](unsigned long long j) {
    return rescaled ? (double)xs[j] / p : (double)xs[j];
  };
  double sum = 0;
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes) sum = sum + value(j);
  const double mean = block_sum(sum, shared) / count;
  double largest = -__longlong_as_double(0x7ff0000000000000LL);
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes)
    largest = larger(largest, fabs(value(j) - mean), false);
  largest = block_max(largest, shared, false);
  const double root = rescaled ? sqrt(fabs(epsilon)) / p : sqrt(fabs(epsilon));
  const double scale = largest != largest ? largest
      : (root != root ? root : (largest > root ? largest : root));
  double shifted = 0;
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes)
    shifted = shifted + (value(j) - mean) / scale;
  const double center = block_sum(shifted, shared) / count;
  double squares = 0;
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes) {
    const double deviation = (value(j) - mean) / scale - center;
    squares = squares + deviation * deviation;
  }
  double stabilizer;
  if (rescaled) {
    const double ratio = root / scale;
    stabilizer = copysign(ratio * ratio, epsilon);
  } else {
    stabilizer = epsilon / scale / scale;
  }
  const double deviation = sqrt(block_sum(squares, shared) / count + stabilizer);
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes)
    ys[j] = (OUT)(((value(j) - mean) / scale) / deviation);
  if (threadIdx.x == 0) {
    scale_out[row] = scale;
    reciprocal_out[row] = 1.0 / deviation;
  }
}
)CUDA";
  });
  std::vector<launch> launches{
      {static_cast<uint64_t>(rows) * thread_lanes,
       {address(x), address(normalized), address(scale), address(reciprocal),
        double_bits(epsilon), double_bits(p), rescaled ? 1u : 0u, cols}}};
  enqueue_rows(source, launches, {x, normalized, scale, reciprocal});
  return {scale, normalized, reciprocal};
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_layer_norm_fwd(
    b_lean_obj_arg input, b_lean_obj_arg gamma, b_lean_obj_arg beta,
    uint32_t rows, uint32_t cols, double epsilon) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_layer_norm_fwd, input, gamma, beta, rows, cols,
                       epsilon);
  return invoke([&] {
    require(rows > 0 && cols > 0, "layerNormFwd: dimensions must be positive");
    const auto matrix = checked(input, {rows, cols});
    auto weight = checked(gamma, {cols});
    auto bias = checked(beta, {cols});
    const auto dtype = weight.scalar_type();
    // Normalization.normalizedRows on the rows of the input, in binary64, one kernel a pass
    // (`layer_norm_rows`): the scale of each row, its normalized entries and the reciprocal of its
    // standard deviation. Each centered row is divided by its scale, the IEEE maximum of its
    // largest magnitude and the root, before it is squared, and the stabilizer of the scale takes
    // the place of epsilon in the variance. The variance of the scaled row centers it again, and
    // its root is taken as it stands. The binary64 row keeps the double-centered intermediate that
    // TorchLean's large-common-offset regression needs, which binary32 `native_layer_norm` loses.
    // A 16-bit row is widened first and its normalized entries are rounded once from binary64.
    const auto x = sixteen_bit(matrix.scalar_type()) ? aten<"to.dtype">(matrix, kDouble) : matrix;
    const auto written = dtype == kFloat ? kFloat : kDouble;
    const auto pass = [&](double p, bool rescaled) {
      auto [scale, normalized, reciprocal] =
          layer_norm_rows(x, written, rows, cols, epsilon, p, rescaled);
      if (written != dtype) normalized = narrowed(normalized, dtype);
      return std::tuple{std::move(scale), std::move(normalized), std::move(reciprocal)};
    };
    auto [scale, normalized, reciprocal] = pass(1.0, false);
    auto inverse = narrowed(aten<"div.Tensor">(reciprocal, scale), dtype);
    // A row's scale is not finite where a centered entry or epsilon is not finite, as where the
    // row's sum overflows binary64. In such a row, a normalized entry or inverse standard
    // deviation that is not finite is that of the rescaled steps of normalizedRows, where that is
    // finite (Tensor.orFiniteWhere): on the row divided by p = 2 ^ (floor(log2 cols) + 2), with
    // r = sqrt |epsilon| / p in place of sqrt |epsilon| and (r / scale) ^ 2 with the sign of
    // epsilon in place of epsilon / scale / scale, so that the scale is positive wherever r is,
    // also where epsilon / p ^ 2 underflows. These steps run in binary64, where r is at least
    // 2 ^ -570 at a nonzero epsilon for every cols below 2 ^ 32. The inverse standard deviation
    // 1 / std / scale / p falls back to 1 / std / p / scale where it is not finite in the dtype.
    // r is the first pass's device root divided by p, so a host that flushes subnormal operands
    // does not make it zero at a subnormal epsilon.
    //
    // The rescaled steps can replace a value only for binary64 buffers at a finite epsilon, so
    // only those compute them, on every call, and the replacement is selected on the device:
    // no flag is read on the host. A row of a narrower dtype (binary32, binary16, bfloat16) has
    // entries below 2^128 in magnitude, so with finite entries its binary64 sum, mean and centered
    // entries are finite and, at a finite epsilon, so is its scale; a row whose scale is not
    // finite has an infinite or NaN entry, the same entry of the rescaled row is infinite or NaN,
    // its rescaled scale is infinite or NaN (ATen's amax and maximum propagate NaN), and every
    // rescaled normalized entry and inverse standard deviation is NaN, never taken. At an infinite
    // or NaN epsilon the rescaled stabilizer (r / scale) ^ 2 is NaN in every row (r and the
    // rescaled scale are infinite or NaN), so neither is taken in any dtype.
    if (dtype == kDouble && std::isfinite(epsilon)) {
      const auto overflowed = aten<"logical_not">(finite(scale));
      const double p = std::ldexp(1.0, 33 - __builtin_clz(cols));
      const auto power = full({1, 1}, p, options(scale));
      const auto [rescaled_scale, rescaled_normalized, rescaled_reciprocal] = pass(p, true);
      const auto replace = [&](const Tensor& value, const Tensor& fallback) {
        const auto taken = aten<"logical_and">(
            aten<"logical_and">(overflowed, aten<"logical_not">(finite(value))), finite(fallback));
        return aten<"where.self">(taken, fallback, value);
      };
      normalized = replace(normalized, rescaled_normalized);
      const auto quotient = [](const Tensor& a, const Tensor& b, const Tensor& c) {
        return aten<"div.Tensor">(aten<"div.Tensor">(a, b), c);
      };
      const auto first =
          aten<"to.dtype">(quotient(rescaled_reciprocal, rescaled_scale, power), dtype);
      const auto second =
          aten<"to.dtype">(quotient(rescaled_reciprocal, power, rescaled_scale), dtype);
      inverse = replace(inverse, aten<"where.self">(finite(first), first, second));
    }
    return product(add(aten<"mul.Tensor">(normalized, weight), bias), normalized, inverse);
  });
}

namespace {

// PyTorch's CUDA build keeps its linear-algebra kernels (`geqrf`, `linalg_householder_product`
// and the rest) in libtorch_cuda_linalg, which it loads on the process's first call of one of
// them; two threads making that first call at once fail ("lazy wrapper should be called at most
// once"). So the first call of this function in the process factors a 1 × 1 matrix on `like`'s
// device while every other caller waits, and the library is loaded before any of them goes on.
// Every export that calls an ATen linear-algebra operator calls this first.
void load_linear_algebra(const Tensor& like) {
  static std::once_flag loaded;
  std::call_once(loaded, [&] { aten<"geqrf">(aten<"ones">({1, 1}, options(like))); });
}

}  // namespace

// The orthogonal factor of a Householder QR factorization of an `n × n` matrix, each column
// multiplied by the sign of the triangular factor's diagonal entry
// (`TorchLean.Tensor.householderQ`). `linalg_qr`'s `str mode` cannot pass the stable dispatcher,
// so this calls the two steps of its reduced mode: `geqrf`, whose result holds the triangular
// factor on and above its diagonal, and the product of its Householder reflectors.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_householder_q(
    b_lean_obj_arg object, uint32_t n) {
  return invoke([&] {
    auto a = checked(object, {n, n});
    TORCHLEAN_CHECK(!sixteen_bit(a.scalar_type()),
                    "householderQ: QR factorization supports binary32 and binary64 only, so SOAP "
                    "cannot train in binary16 or bfloat16");
    load_linear_algebra(a);
    const auto factors = aten<"geqrf">(a);
    const auto q = aten<"linalg_householder_product">(factors[0], factors[1]);
    const auto diagonal = aten<"diagonal">(factors[0]);
    const auto ones = aten<"ones_like">(diagonal);
    const auto sign = where(
        aten<"lt.Tensor">(diagonal, scalar_for(diagonal, std::int64_t{0})), aten<"neg">(ones), ones);
    return box(torchlean::reshape(
        aten<"contiguous">(aten<"mul.Tensor">(q, aten<"unsqueeze">(sign, 0))), {-1}));
  });
}

// The `m × n` matrix `object` with its rows and columns reindexed, `y[i, j] = x[rows[i], cols[j]]`.
// Entries are copied, not computed, so every value keeps its bits.
// The row-major `m × n` matrix `x` with its rows and columns reindexed by device index buffers,
// `y[i, j] = x[rows[i], cols[j]]`: `rows` holds `m` and `cols` `n` integers, each below its extent,
// in any floating-point dtype (exact up to 2^24 in binary32). Entries are copied, so every value
// keeps its bits, and nothing is read on the host.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reindex(
    b_lean_obj_arg object, uint32_t m, uint32_t n, b_lean_obj_arg rows, b_lean_obj_arg cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reindex, object, m, n, rows, cols);
  return invoke([&] {
    auto x = checked(object, {m, n});
    const auto r = aten<"to.dtype">(checked(rows, {m}), kLong);
    const auto c = aten<"to.dtype">(checked(cols, {n}), kLong);
    const auto selected = aten<"index_select">(aten<"index_select">(x, 0, r), 1, c);
    return box(torchlean::reshape(aten<"contiguous">(selected), {-1}));
  });
}

// `TorchLean.optim.SOAP.refreshBasis`'s order on the device, in one generated kernel of one block:
// for the `k × k` matrices `basis` and `product = statistic · basis` (binary32 or binary64), the
// estimate of column `j` is the left fold `((0 + t[0, j]) + t[1, j]) + ...` of the terms
// `t = basis * product`, each the product in the buffers' dtype converted to the scalar `A`
// (binary64 when `wide`, else binary32), in `A`; then thread 0 sorts the indices `0, ..., k - 1`
// as `List.mergeSort` does with `le i j = !(e[j] > e[i])`: split at `(k + 1) / 2`, sort both
// halves, merge taking the left one's head when `le` holds. That is the specification's order
// for every estimate, NaN included. Returns the order as binary64 integers and `product` with
// its columns in that order.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_eigen_order(
    b_lean_obj_arg basis_object, b_lean_obj_arg product_object, uint32_t k, uint8_t wide) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_eigen_order, basis_object, product_object, k, wide);
  return invoke([&] {
    const auto basis = aten<"contiguous">(checked(basis_object, {k, k}));
    const auto image = aten<"contiguous">(checked(product_object, {k, k}));
    const auto dtype = basis.scalar_type();
    require((dtype == kFloat || dtype == kDouble) && image.scalar_type() == dtype,
            "eigenOrder: binary32 or binary64 matrices of one dtype expected");
    require(k < (uint32_t{1} << 30), "eigenOrder: the matrices are too large");
    const auto order = aten<"empty.memory_format">({k}, options(basis).dtype(kDouble));
    if (k == 0) return product(order, torchlean::reshape(image, {-1}));
    const auto scratch = aten<"empty.memory_format">(
        {3 * static_cast<int64_t>(k)}, options(basis).dtype(kLong));
    const size_t source_key = (dtype == kFloat ? 0 : 2) + (wide ? 1 : 0);
    const auto& source = kernel_text_of<4>(source_key, [&]() -> std::string {
      return std::string("typedef ") + (dtype == kFloat ? "float" : "double") +
        " D;\ntypedef " + (wide ? "double" : "float") + R"CUDA( A;
// List.mergeSort's tree without recursion: each frame is a range, sorted by its first half
// ((n + 1) / 2 entries), then its second half, then their merge.
__device__ void merge_sort(long long* a, long long* tmp, long long n, const A* e) {
  long long start[64], length[64];
  int stage[64], top = 0;
  start[0] = 0;
  length[0] = n;
  stage[0] = 0;
  top = 1;
  while (top > 0) {
    const int f = top - 1;
    const long long len = length[f], h = (len + 1) / 2, base = start[f];
    if (len < 2) { --top; continue; }
    if (stage[f] < 2) {
      const long long child = stage[f] == 0 ? base : base + h;
      const long long size = stage[f] == 0 ? h : len - h;
      ++stage[f];
      start[top] = child;
      length[top] = size;
      stage[top] = 0;
      ++top;
      continue;
    }
    long long* x = a + base;
    long long i = 0, j = h, o = 0;
    while (i < h && j < len) {
      if (!(e[x[j]] > e[x[i]])) tmp[o++] = x[i++];
      else tmp[o++] = x[j++];
    }
    while (i < h) tmp[o++] = x[i++];
    while (j < len) tmp[o++] = x[j++];
    for (o = 0; o < len; ++o) x[o] = tmp[o];
    --top;
  }
}
extern "C" __global__ void torchlean_kernel(const D* basis, const D* product, double* order,
    long long* scratch, unsigned long long k) {
  A* estimates = (A*)scratch;
  long long* index = scratch + k;
  long long* tmp = scratch + 2 * k;
  for (unsigned long long j = threadIdx.x; j < k; j += blockDim.x) {
    A sum = 0;
    for (unsigned long long i = 0; i < k; ++i) {
      const D term = basis[i * k + j] * product[i * k + j];
      sum = sum + (A)term;
    }
    estimates[j] = sum;
    index[j] = (long long)j;
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  merge_sort(index, tmp, (long long)k, estimates);
  for (unsigned long long j = 0; j < k; ++j) order[j] = (double)index[j];
}
)CUDA";
    });
    std::vector<launch> launches{
        {thread_lanes,
         {address(basis), address(image), address(order), address(scratch), k}}};
    enqueue_rows(source, launches, {basis, image, order, scratch});
    const auto columns = aten<"index_select">(image, 1, aten<"to.dtype">(order, kLong));
    return product(order, torchlean::reshape(aten<"contiguous">(columns), {-1}));
  });
}

// Whether the largest magnitude of the buffer's entries, NaN entries ignored, is not finite: an
// infinite entry, or every entry NaN. One guard reads the answer.
extern "C" LEAN_EXPORT uint8_t torchlean_cuda_buffer_largest_nonfinite(b_lean_obj_arg object) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_largest_nonfinite, object);
  return invoke([&]() -> uint8_t {
    const auto x = tensor(object);
    if (x.numel() == 0) return 0;
    const auto largest =
        exact::extremum(aten<"abs">(x), 1, static_cast<uint64_t>(x.numel()), 1, true,
                        exact::Nans::ignore);
    return torchlean::replay::guard(
               aten<"logical_not">(aten<"all">(aten<"isfinite">(largest)))) ? 1 : 0;
  });
}

// The two transforms are replayable: cuFFT runs on the current stream, reads no device value on the
// host, and finds the plan of a recorded call in ATen's plan cache when the replay captures it.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_rfft1d_packed(
    b_lean_obj_arg input, uint32_t batch, uint32_t n) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_rfft1d_packed, input, batch, n);
  return invoke([&] {
    require(n > 0, "rfft1dPacked: length must be positive");
    auto x = checked(input, {batch, n});
    element_count({batch, n / 2 + 1, 2});
    if (batch == 0) return box(aten<"empty.memory_format">({0}, options(x)));
    // norm "backward" is fft_rfft's default None, the `str? norm` the stable dispatcher passes.
    return box(through_binary32(x, [&](const Tensor& values) {
      return aten<"view_as_real">(aten<"fft_rfft">(values, n, 1));
    }));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_irfft1d_packed(
    b_lean_obj_arg input, uint32_t batch, uint32_t n, uint8_t normalized) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_irfft1d_packed, input, batch, n, normalized);
  return invoke([&] { return box(inverse_real_fft(input, batch, n, normalized != 0)); });
}

// `LibTorch.Buffer.selectiveScan`: the states of the diagonal scan, each coefficient in its
// layout `layout_a` or `layout_b`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_selective_scan_diag_fwd(
    b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg x, b_lean_obj_arg initial,
    uint32_t steps, uint32_t state, uint8_t layout_a, uint8_t layout_b) {
  return invoke([&] {
    auto inputs = scan_inputs(a, b, x, initial, steps, state, layout_a, layout_b);
    return box(affine_scan(inputs.a, aten<"mul.Tensor">(inputs.b, inputs.x), inputs.initial));
  });
}

// `LibTorch.Buffer.selectiveScanBackward`: the gradients of the four inputs, each coefficient's
// in its layout.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_selective_scan_diag_bwd(
    b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg x, b_lean_obj_arg initial,
    b_lean_obj_arg output, b_lean_obj_arg dout, uint32_t steps, uint32_t state, uint8_t layout_a,
    uint8_t layout_b, uint32_t need) {
  return invoke([&] {
    auto inputs = scan_inputs(a, b, x, initial, steps, state, layout_a, layout_b);
    return scan_backward(inputs, checked(output, {steps, state}), checked(dout, {steps, state}),
                         need);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_broadcast_to(
    b_lean_obj_arg input, b_lean_obj_arg input_dims,
    b_lean_obj_arg output_dims, b_lean_obj_arg axis_map) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_broadcast_to,
                       input, input_dims, output_dims, axis_map);
  return invoke([&] {
    auto shape = broadcast_shape(input_dims, output_dims, axis_map);
    const auto value = tensor(input);
    require_size(value, shape.input);
    // An input with a zero extent broadcasts to an output with that extent.
    if (element_count(shape.output) == 0) return box(no_entries(value));
    // Where nothing expands and the input's axes keep their order, the output's words are the
    // input's in order, and it shares them as a copy does (`share`).
    if (element_count(shape.output) == element_count(shape.input) &&
        shape.ordered) {
      return box(torchlean::share(value));
    }
    // The output as one strided view of the input's run, copied once into row-major order.
    AtenTensorHandle view = nullptr;
    check(aoti_torch__reinterpret_tensor(value.get(), static_cast<int64_t>(shape.output.size()),
                                         shape.output.data(), shape.strides.data(), 0, &view));
    return box(fresh(Tensor(view)));
  });
}

// The `planes` outputs of the generated direct-read kernel of a kernel family
// (`TorchLean.LibTorch.Families`): `generate`, a Lean `Unit → TorchLean.Kernel.CUDA.Direct`, gives
// it when the cache keeps none under `key` (`direct_source`, owner `families`). Its inputs are,
// with `tables` set, the two index tables of the dtype (`index_tables`), as long as the kernel's
// extents ask, and then `inputs`, buffers of one dtype on one device; in a 16-bit dtype, which has no
// such tables, the kernel is the family's binary32 text over the dtype's words.
// Its output of `count` entries is allocated uninitialized, since its threads store each entry
// once when its guard passes (`TorchLean.Kernel.Thread.Program.Owns`), so the input extents its
// guard checks are checked here first. The output is split into `planes` parts of
// `count / planes` entries each, in order, views of its storage (`part_of`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_generated(
    b_lean_obj_arg generate, b_lean_obj_arg key, b_lean_obj_arg inputs, uint32_t planes,
    uint8_t tables) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_generated, generate, key, inputs, planes, tables);
  return invoke([&] {
    const size_t given = lean_array_size(inputs);
    require(given > 0 && planes > 0, "generated kernel: no input or no output plane");
    std::vector<Tensor> given_tensors;
    given_tensors.reserve(given);
    for (size_t i = 0; i < given; ++i)
      given_tensors.push_back(tensor(lean_array_get_core(inputs, i)));
    const auto dtype = given_tensors.front().scalar_type();
    for (const auto& operand : given_tensors)
      require(operand.scalar_type() == dtype &&
                  operand.device() == given_tensors.front().device(),
              "generated kernel: inputs of one dtype and device expected");
    const auto launch = direct_source("families", string_of(key), generate, dtype);
    TORCHLEAN_CHECK(launch.kernel.text && !launch.kernel.text->empty(),
                    "generated kernel: the family has no kernel at ", string_of(key));
    const size_t extra = tables ? 2 : 0;
    TORCHLEAN_CHECK(launch.need.size() == given + extra && launch.count % planes == 0,
                    "generated kernel: the kernel's inputs or planes are not the call's at ",
                    string_of(key));
    std::vector<Tensor> operands;
    operands.reserve(given + extra);
    if (tables) {
      auto [high, low] = index_tables(dtype, std::max(launch.need[0], launch.need[1]));
      operands.push_back(std::move(high));
      operands.push_back(std::move(low));
    }
    for (auto& operand : given_tensors) operands.push_back(std::move(operand));
    for (size_t i = 0; i < operands.size(); ++i)
      TORCHLEAN_CHECK(static_cast<uint64_t>(operands[i].numel()) >= launch.need[i],
                      "generated kernel: input ", i,
                      " holds fewer scalars than the kernel reads at ", string_of(key));
    const auto output = run_kernel(launch.kernel, operands, dtype, launch.count, 1, false,
                                   launch.threads, launch.lanes);
    const auto part = static_cast<int64_t>(launch.count / planes);
    lean_object* array = lean_alloc_array(planes, planes);
    for (uint32_t j = 0; j < planes; ++j)
      lean_array_set_core(array, j, box(torchlean::elementwise::part_of(output, j * part, part)));
    return array;
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_from_broadcast(
    b_lean_obj_arg dout, b_lean_obj_arg input_dims,
    b_lean_obj_arg output_dims, b_lean_obj_arg axis_map) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_from_broadcast,
                       dout, input_dims, output_dims, axis_map);
  return invoke([&] {
    auto shape = broadcast_shape(input_dims, output_dims, axis_map);
    const auto value = tensor(dout);
    require_size(value, shape.output);
    const int64_t input_size = element_count(shape.input);
    if (input_size == 0 || element_count(shape.output) == 0) {
      return box(aten<"zeros">({input_size}, options(value)));
    }
    auto dy = torchlean::reshape(value, shape.output);
    std::vector<int64_t> permutation;
    std::vector<int64_t> kept(shape.input.size(), -1);
    for (size_t axis = 0; axis < shape.map.size(); ++axis) {
      const int64_t mapped = shape.map[axis];
      if (mapped == 0 || shape.input[mapped - 1] == 1) {
        permutation.push_back(static_cast<int64_t>(axis));
      } else {
        kept[mapped - 1] = static_cast<int64_t>(axis);
      }
    }
    for (int64_t axis : kept) {
      if (axis >= 0) permutation.push_back(axis);
    }
    // Reduced coordinates come first in their original row-major order;
    // surviving axes are then arranged in input order.
    auto matrix = torchlean::reshape(aten<"permute">(dy, permutation),
                                  {dy.numel() / input_size, input_size});
    return box(column_sum(matrix, unstable::deterministic()));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_swap_adjacent_at_depth(
    b_lean_obj_arg input, b_lean_obj_arg dims, uint32_t depth) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_swap_adjacent_at_depth,
                       input, dims, depth);
  return invoke([&] {
    auto shape = shape_array(dims);
    require(static_cast<uint64_t>(depth) + 1 < shape.size(),
            "swapAdjacentAtDepth: invalid depth");
    const auto value = tensor(input);
    require_size(value, shape);
    if (element_count(shape) == 0) return box(no_entries(value));
    return box(fresh(aten<"transpose.int">(torchlean::reshape(value, shape), depth,
                                           static_cast<int64_t>(depth) + 1)));
  });
}

// `LibTorch.Buffer.concatAxis`: the buffers of `parts`, part `k` viewed as `(outer, extents[k],
// inner)`, joined along the middle axis by ATen's `cat` in one launch, every word a copy; the
// parts are of one dtype on one device. Replayable: device work only.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_concat_axis(
    b_lean_obj_arg parts, b_lean_obj_arg extents, uint32_t outer, uint32_t inner) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_concat_axis, parts, extents, outer, inner);
  return invoke([&] {
    const auto sizes = dimensions(extents, "concatAxis: an extent exceeds UInt32");
    const size_t given = lean_array_size(parts);
    require(given > 0 && given == sizes.size(), "concatAxis: one extent per part expected");
    std::vector<Tensor> views;
    views.reserve(given);
    int64_t total = 0;
    for (size_t k = 0; k < given; ++k) {
      auto part = tensor(lean_array_get_core(parts, k));
      require(k == 0 || (part.scalar_type() == views[0].scalar_type() &&
                         part.device() == views[0].device()),
              "concatAxis: parts of one dtype and device expected");
      views.push_back(checked(part, {static_cast<int64_t>(outer), sizes[k],
                                     static_cast<int64_t>(inner)}));
      total += sizes[k];
    }
    const auto joined = aten<"cat">(views, 1);
    return box(torchlean::reshape(joined, {static_cast<int64_t>(outer) * total *
                                           static_cast<int64_t>(inner)}));
  });
}

// `Buffer.cumsumAxis`: the prefix sums of the `(outer, n, inner)` fibers of the input along the middle axis in
// the order `blocked width` (`exact::scan`). Replayable: device work only.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_cumsum_axis(
    b_lean_obj_arg input, uint32_t outer, uint32_t n, uint32_t inner, uint32_t width,
    uint8_t reverse) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_cumsum_axis, input, outer, n, inner, width, reverse);
  return invoke([&] {
    return box(exact::scan(checked(input, {outer, n, inner}), outer, n, inner, width,
                           reverse != 0));
  });
}

// `LibTorch.Buffer.reducePairwise`: the sums of the `(outer, extent, inner)` fibers along the
// middle axis in the order `ReduceOrder.pairwise` (`exact::pairwise`). Replayable: device work only.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_pairwise(
    b_lean_obj_arg input, uint32_t outer, uint32_t extent, uint32_t inner) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_pairwise, input, outer, extent, inner);
  return invoke([&] {
    const auto x = checked(input, {outer, extent, inner});
    return box(exact::pairwise(x, outer, extent, inner));
  });
}

// The sums of the `[outer, extent, inner]` view of `input` along its middle axis by the reduction
// tree whose post-order program is the Lean `Array` of naturals `code`, holding at most `depth`
// values at once (`exact::tree`). The program goes up as an upload (`cached_naturals`), which a
// replay stages, and its length and depth are scalar arguments. Replayable.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_tree(
    b_lean_obj_arg input, uint32_t outer, uint32_t extent, uint32_t inner, b_lean_obj_arg code,
    uint32_t length, uint32_t depth) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_tree, input, outer, extent, inner, code,
                       length, depth);
  return invoke([&] {
    const auto x = checked(input, {outer, extent, inner});
    require(lean_array_size(code) == length && length >= 1, "reduceTree: a program expected");
    const auto program = cached_naturals(code, kLong);
    return box(exact::tree(x, outer, extent, inner, program, depth));
  });
}

// The sums of the `[outer, extent, inner]` view of `input` along its middle axis in the order
// `ReduceOrder.grid` with `2^levels` lanes a block and at most `blocks` blocks a pass
// (`exact::grid`). Replayable: device work only.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_grid(
    b_lean_obj_arg input, uint32_t outer, uint32_t extent, uint32_t inner, uint32_t levels,
    uint64_t blocks) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_grid, input, outer, extent, inner, levels,
                       blocks);
  return invoke([&] {
    const auto x = checked(input, {outer, extent, inner});
    return box(exact::grid(x, outer, extent, inner, levels, blocks));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_sum_axis(
    b_lean_obj_arg input, b_lean_obj_arg dims, uint32_t axis) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_sum_axis,
                       input, dims, axis);
  return invoke([&] {
    auto shape = shape_array(dims);
    const auto value = tensor(input);
    require_size(value, shape);
    if (shape.empty()) return box(aten<"clone">(torchlean::reshape(value, shape)));
    require(axis < shape.size(), "reduceSumAxis: invalid axis");
    // The sums of an empty input are empty sums, `+0`; their number is checked, since the other
    // extents of an empty shape are not bounded by its size.
    if (element_count(shape) == 0) {
      std::vector<int64_t> output_shape;
      for (size_t i = 0; i < shape.size(); ++i)
        if (i != axis) output_shape.push_back(shape[i]);
      return box(aten<"zeros">({element_count(output_shape)}, options(value)));
    }
    // A nonempty input holds `outer * extent * inner` entries, so neither product overflows.
    int64_t outer = 1, inner = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i < axis) outer *= shape[i];
      if (i > axis) inner *= shape[i];
    }
    if (!unstable::deterministic()) {
      return box(aten<"sum.dim_IntList">(torchlean::reshape(value, shape), {axis}));
    }
    // The fold in order along the axis of the `[outer, extent, inner]` view, read in place; a
    // native buffer holds one of the four dtypes `exact::ordered` folds.
    return box(exact::ordered(value, outer, shape[axis], inner));
  });
}

namespace {

// A handle on the tensor `make` gives, resident index data for a call on the device of `buffer`, made
// outside any replay region: the region's calls read it as an outside buffer, so a replay copies it
// on the device and stages no index again.
template <class Make>
lean_obj_res resident_index(b_lean_obj_arg buffer, const Make& make) {
  const torchlean::replay::Depth outside;
  return invoke([&] {
    torchlean::on(static_cast<std::int32_t>(torchlean_cuda_buffer_device(buffer)));
    return box(make());
  });
}

// The calls of the gather and the scatters with their index data as buffers. Replayable.
lean_obj_res gather_indexed(b_lean_obj_arg input, uint32_t count, b_lean_obj_arg index,
                            b_lean_obj_arg rest) {
  TORCHLEAN_REPLAYABLE(gather_indexed, input, count, index, rest);
  return invoke([&] {
    return box(gather_outer(checked(input, {count}), torchlean::tensor(index), rest));
  });
}

lean_obj_res scatter_planned(b_lean_obj_arg input, b_lean_obj_arg values, uint32_t count,
                             uint32_t entries, b_lean_obj_arg plan, b_lean_obj_arg rest,
                             uint8_t fold) {
  TORCHLEAN_REPLAYABLE(scatter_planned, input, values, count, entries, plan, rest, fold);
  return invoke([&] {
    return box(scatter_outer(checked(input, {count}), checked(values, {entries}),
                             torchlean::reshape(torchlean::tensor(plan), {2, -1}), rest,
                             static_cast<Fold>(fold)));
  });
}

// The scatter of `values` into `input` by `fold` at the positions of `base` and `rest`.
lean_obj_res scatter_at(b_lean_obj_arg input, b_lean_obj_arg values, uint32_t count,
                        b_lean_obj_arg base, b_lean_obj_arg rest, Fold fold) {
  uint32_t entries = 0;
  lean_object* plan = resident_index(input, [&] {
    entries = static_cast<uint32_t>(outer_count(base, rest));
    return scatter_plan(base, rest);
  });
  lean_object* result =
      scatter_planned(input, values, count, entries, plan, rest, static_cast<uint8_t>(fold));
  lean_dec(plan);
  return result;
}

}  // namespace

// `Buffer.gatherOuter`: the bases as resident index data (`resident_naturals`), then the gather
// (`gather_indexed`), which a replay region records.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_gather_outer(
    b_lean_obj_arg input, uint32_t count, b_lean_obj_arg base, b_lean_obj_arg rest) {
  lean_object* index = resident_index(input, [&] {
    outer_count(base, rest);
    return resident_naturals(base);
  });
  lean_object* result = gather_indexed(input, count, index, rest);
  lean_dec(index);
  return result;
}

// `Buffer.scatterAddOuter`: the plan of the positions as resident index data (`scatter_plan`), then
// the ordered sums (`scatter_outer`), which a replay region records.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scatter_add_outer(
    b_lean_obj_arg input, b_lean_obj_arg values, uint32_t count, b_lean_obj_arg base,
    b_lean_obj_arg rest) {
  return scatter_at(input, values, count, base, rest, Fold::sum);
}

// `Buffer.scatterExtremumOuter`: `torchlean_cuda_buffer_scatter_add_outer` with IEEE maximum
// (`maximum` true) or minimum as the fold.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scatter_extremum_outer(
    b_lean_obj_arg input, b_lean_obj_arg values, uint32_t count, b_lean_obj_arg base,
    b_lean_obj_arg rest, uint8_t maximum) {
  return scatter_at(input, values, count, base, rest, maximum ? Fold::maximum : Fold::minimum);
}

// The base and update pullbacks of `torchlean_cuda_buffer_scatter_extremum_outer` at its output and
// a cotangent, in that order (`scatter_extremum_outer_backward`). Replayable as `gather_outer`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scatter_extremum_outer_bwd(
    b_lean_obj_arg input, b_lean_obj_arg values, b_lean_obj_arg output, b_lean_obj_arg gradient,
    uint32_t count, b_lean_obj_arg base, b_lean_obj_arg rest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scatter_extremum_outer_bwd, input, values, output,
                       gradient, count, base, rest);
  return invoke([&] {
    const auto entries = outer_count(base, rest);
    auto [dx, dv] = scatter_extremum_outer_backward(
        checked(input, {count}), checked(values, {entries}), checked(output, {count}),
        checked(gradient, {count}), base, rest);
    return product(std::move(dx), std::move(dv));
  });
}

// The buffer of shape `dims` reversed along each axis of `axes`, which are distinct and below the
// rank. Entries are copied, so every value keeps its bits.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_flip(
    b_lean_obj_arg input, b_lean_obj_arg dims, b_lean_obj_arg axes) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_flip, input, dims, axes);
  return invoke([&] {
    const auto shape = shape_array(dims);
    const auto value = tensor(input);
    require_size(value, shape);
    const auto reversed = dimensions(axes, "flip: axis exceeds UInt32");
    std::vector<bool> seen(shape.size(), false);
    for (const int64_t axis : reversed) {
      require(axis < static_cast<int64_t>(shape.size()), "flip: axis out of range");
      require(!seen[axis], "flip: repeated axis");
      seen[axis] = true;
    }
    if (element_count(shape) == 0) return box(no_entries(value));
    if (reversed.empty()) return box(aten<"clone">(torchlean::reshape(value, {-1})));
    return box(torchlean::reshape(aten<"flip">(torchlean::reshape(value, shape), reversed), {-1}));
  });
}

// The view of `x` of shape `shape` at `starts[a] + steps[a] * i` for `i < counts[a]` along every
// axis `a` (ATen's `slice` along each axis), checked against the shape.
Tensor strided_view(const Tensor& x, ints shape, ints starts, ints steps, ints counts,
                    const char* name) {
  require(starts.size() == shape.size() && steps.size() == shape.size() &&
              counts.size() == shape.size(), name);
  auto view = torchlean::reshape(x, shape);
  for (size_t a = 0; a < shape.size(); ++a) {
    require(steps[a] > 0, name);
    if (counts[a] == 0) continue;
    const int64_t last = starts[a] + steps[a] * (counts[a] - 1);
    require(last < shape[a], name);
    view = aten<"slice.Tensor">(view, static_cast<int64_t>(a), starts[a], last + 1, steps[a]);
  }
  return view;
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_strided_slice(
    b_lean_obj_arg input, b_lean_obj_arg dims, b_lean_obj_arg starts, b_lean_obj_arg steps,
    b_lean_obj_arg counts) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_strided_slice, input, dims, starts, steps, counts);
  return invoke([&] {
    const auto shape = shape_array(dims);
    const auto out = shape_array(counts);
    const auto value = tensor(input);
    require_size(value, shape);
    if (element_count(out) == 0) return box(no_entries(value));
    const auto view = strided_view(value, shape, shape_array(starts), shape_array(steps), out,
                                   "strided slice: positions outside the shape");
    return box(aten<"clone">(torchlean::reshape(aten<"contiguous">(view), {-1})));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_strided_embed(
    b_lean_obj_arg base, b_lean_obj_arg input, b_lean_obj_arg dims, b_lean_obj_arg starts,
    b_lean_obj_arg steps, b_lean_obj_arg counts) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_strided_embed, base, input, dims, starts, steps,
                       counts);
  return invoke([&] {
    const auto shape = shape_array(dims);
    const auto out = shape_array(counts);
    const auto whole = tensor(base);
    const auto value = tensor(input);
    require_size(whole, shape);
    require_size(value, out);
    require(whole.scalar_type() == value.scalar_type(), "strided embed: two dtypes");
    if (element_count(shape) == 0) return box(no_entries(whole));
    auto result = aten<"clone">(torchlean::reshape(whole, shape));
    if (element_count(out) != 0) {
      auto view = strided_view(result, shape, shape_array(starts), shape_array(steps), out,
                               "strided embed: positions outside the shape");
      aten<"copy_">(view, torchlean::reshape(value, out));
    }
    return box(torchlean::reshape(result, {-1}));
  });
}

}  // namespace torchlean::operators
