// Losses over a class axis: softmax cross-entropy with its logits and target pullbacks, and
// distillation, with its loss and its student gradient.
#include "torchlean_libtorch.h"
#include "replay.h"

#include <cmath>
#include <limits>

namespace torchlean::operators {

namespace {

using namespace torchlean;

constexpr double kNegativeInfinity = -std::numeric_limits<double>::infinity();

// `log1p(x)`, and `x` itself where |x| < 2^-p for the dtype's p-bit significand: there `log1p x`
// is `x (1 - x/2 + ...)`, whose correction is below half an ulp of `x`, so `x` is the correctly
// rounded value, which the device's `log1p`, within its bound, need not return.
Tensor guarded_log1p(const Tensor& x) {
  const auto dtype = x.scalar_type();
  const int digits = dtype == kDouble ? 53 : dtype == kFloat ? 24 : dtype == kHalf ? 11 : 8;
  return where(aten<"lt.Tensor">(aten<"abs">(x), scalar_for(x, std::ldexp(1.0, -digits))), x,
               math_function<"log1p">(x));
}

Tensor log_normalizer(const Tensor& shifted, const Tensor& pivot, int64_t axis) {
  // scatter.src with zeros writes what scatter.value with 0 writes, whose Scalar the stable
  // dispatcher cannot pass. Each row has one pivot.
  const auto others = aten<"scatter.src">(math_function<"exp">(shifted), axis, pivot,
                                          aten<"zeros">(pivot.sizes(), options(shifted)));
  return guarded_log1p(aten<"sum.dim_IntList">(others, {axis}, true));
}

Tensor cross_entropy_normalizer(const Tensor& x, const Tensor& shifted,
                                const Tensor& pivot, int64_t axis) {
  const auto zeros = aten<"zeros">(pivot.sizes(), options(x));
  const auto tail = aten<"sum.dim_IntList">(
      aten<"scatter.src">(math_function<"exp">(shifted), axis, pivot, zeros), {axis}, true);
  const auto normalizer = guarded_log1p(tail);
  if (x.size(axis) <= 1) return normalizer;

  // Individual tail exponentials may round to zero even when their combined mass is
  // representable. This uses the formula and the branch tests of CrossEntropy.twoLevelAt, not
  // its bits: ATen sums in its own order, half and bfloat16 in float32, and its exp and log1p are
  // not correctly rounded. Unlike CrossEntropy.log1pSum it does not rescale the inner sum, so a
  // row where log1p of that sum is not finite takes the one-level normalizer.
  const auto without_pivot = aten<"scatter.src">(
      x, axis, pivot, add(zeros, scalar_for(x, kNegativeInfinity)));
  const auto runner_up = aten<"argmax">(without_pivot, axis, true);
  const auto runner_value = aten<"gather">(x, axis, runner_up);
  const auto largest = aten<"gather">(x, axis, pivot);
  const auto inner = aten<"scatter.src">(
      aten<"scatter.src">(math_function<"exp">(sub(x, runner_value)), axis, pivot, zeros),
      axis, runner_up, zeros);
  const auto others = math_function<"exp">(add(sub(runner_value, largest),
      guarded_log1p(aten<"sum.dim_IntList">(inner, {axis}, true))));
  const auto two_level = guarded_log1p(others);
  const auto finite_result = aten<"logical_not">(aten<"any.dim">(
      aten<"logical_not">(aten<"isfinite">(sub(shifted, two_level))), axis, true));
  const auto use_two_level = aten<"logical_and">(
      aten<"ne.Tensor">(runner_up, pivot), aten<"logical_and">(
      aten<"logical_not">(aten<"isinf">(largest)), aten<"logical_and">(
      aten<"logical_not">(aten<"isinf">(runner_value)), aten<"logical_and">(
      aten<"eq.Tensor">(tail, zeros), aten<"logical_and">(
      aten<"isfinite">(others), finite_result)))));
  return where(use_two_level, two_level, normalizer);
}

// The log-softmax of the logits `x` along `axis` with the parts of it that the weighted terms
// read: the value `largest` of each fiber's pivot (ATen's argmax) and its normalizer, one entry per
// fiber (`keepdim`), and the log-probabilities `logp = (x - largest) - normalizer`. The normalizer
// is the two-level one of `cross_entropy_normalizer`, or with `two_level` false `log_normalizer`'s.
// The cross-entropy node keeps the three as its workspace, so its pullbacks start from them.
struct LogSoftmax {
  Tensor largest;
  Tensor normalizer;
  Tensor logp;
};

LogSoftmax log_softmax(const Tensor& x, int64_t axis, bool two_level = true) {
  const auto pivot = aten<"argmax">(x, axis, true);
  auto largest = aten<"gather">(x, axis, pivot);
  const auto shifted = sub(x, largest);
  auto normalizer = two_level ? cross_entropy_normalizer(x, shifted, pivot, axis)
                              : log_normalizer(shifted, pivot, axis);
  auto logp = sub(shifted, normalizer);
  return {std::move(largest), std::move(normalizer), std::move(logp)};
}

// The terms `weights * logp` of the logits `x` with the parts `log_softmax` gives, a term whose
// log-probability is not finite computed from the original logits.
Tensor weighted_terms(const Tensor& x, const Tensor& weights, const LogSoftmax& parts) {
  const auto& logp = parts.logp;
  const auto finite_logp = finite(logp);
  const auto direct = aten<"mul.Tensor">(
      weights, where(finite_logp, logp, aten<"zeros_like">(logp)));
  const auto difference = sub(parts.largest, x);
  const auto finite_difference = finite(difference);
  // Weight opposite-sign finite operands before an overflowing subtraction. This also avoids
  // halving a small derivative contribution. Nonfinite original inputs still propagate NaN.
  const auto gap = where(finite_difference,
      aten<"mul.Tensor">(weights, where(finite_difference, difference,
                                                     aten<"zeros_like">(difference))),
      sub(aten<"mul.Tensor">(weights, parts.largest), aten<"mul.Tensor">(weights, x)));
  return where(finite_logp, direct,
               aten<"neg">(add(aten<"mul.Tensor">(weights, parts.normalizer), gap)));
}

Tensor weighted_log_softmax(const Tensor& x, const Tensor& weights, int64_t axis,
                            bool two_level = true) {
  return weighted_terms(x, weights, log_softmax(x, axis, two_level));
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_distill(
    b_lean_obj_arg student, b_lean_obj_arg teacher, b_lean_obj_arg dimensions,
    uint32_t axis, uint8_t mean, uint8_t gradient) {
  return invoke([&] {
    const auto shape = shape_array(dimensions);
    require(axis < shape.size(), "distill: class axis out of range");
    const auto student_value = tensor(student);
    const auto teacher_value = tensor(teacher);
    require_size(student_value, shape);
    require_size(teacher_value, shape);
    require(student_value.scalar_type() == teacher_value.scalar_type(),
            "distill: student/teacher dtype mismatch");
    // The empty loss is the negated empty sum, `-0`, and the empty gradient is empty.
    if (element_count(shape) == 0) {
      return box(gradient ? no_entries(student_value)
                          : aten<"neg">(aten<"zeros">({}, options(student_value))));
    }
    const auto x = torchlean::reshape(student_value, shape);
    const auto t = torchlean::reshape(teacher_value, shape);
    const auto samples = x.numel() / shape[axis];
    const auto p = aten<"softmax.int">(t, axis, t.scalar_type());
    if (!gradient) {
      // A zero teacher weight must not multiply an infinite student log-probability.
      const auto terms = where(aten<"eq.Tensor">(p, scalar_for(p, std::int64_t{0})),
                               aten<"zeros_like">(x), weighted_log_softmax(x, p, axis, false));
      const auto total = aten<"neg">(aten<"sum">(terms));
      return box(mean ? divide_by_count(total, samples) : total);
    }
    const auto q = aten<"softmax.int">(x, axis, x.scalar_type());
    const auto delta = sub(x, t);
    const auto centered =
        sub(delta, aten<"sum.dim_IntList">(aten<"mul.Tensor">(p, delta), {axis}, true));
    const auto ratio = sub(centered, guarded_log1p(aten<"sum.dim_IntList">(
        aten<"mul.Tensor">(p, math_function<"expm1">(centered)), {axis}, true)));
    const auto close = aten<"lt.Tensor">(aten<"abs">(ratio), scalar_for(ratio, std::int64_t{1}));
    // Mask before expm1 as well: the inactive near-field branch must not overflow.
    const auto safe = where(close, ratio, aten<"zeros_like">(ratio));
    const auto difference = where(
        close, aten<"mul.Tensor">(p, math_function<"expm1">(safe)), sub(q, p));
    const auto grad = sub(difference,
        aten<"mul.Tensor">(q, aten<"sum.dim_IntList">(difference, {axis}, true)));
    return box(mean ? divide_by_count(grad, samples) : grad);
  });
}

// The loss, and with `keep` the pullbacks' workspace: the log-probabilities of the logits, the
// normalizer of each fiber and its pivot's value (`LogSoftmax`), in that order; without `keep`
// three empty buffers.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_cross_entropy(
    b_lean_obj_arg logits, b_lean_obj_arg target, b_lean_obj_arg dimensions,
    uint32_t axis, uint8_t mean, uint8_t keep) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_cross_entropy, logits, target, dimensions, axis,
                       mean, keep);
  return invoke([&] {
    const auto shape = shape_array(dimensions);
    require(axis < shape.size(), "cross_entropy: class axis out of range");
    const auto logits_value = tensor(logits);
    const auto target_value = tensor(target);
    require_size(logits_value, shape);
    require_size(target_value, shape);
    require(logits_value.scalar_type() == target_value.scalar_type(),
            "cross_entropy: dtype mismatch");
    const auto none = [&] { return no_entries(logits_value); };
    // The empty loss is the negated empty sum, `-0`.
    if (element_count(shape) == 0) {
      return product(aten<"neg">(aten<"zeros">({}, options(logits_value))), none(), none(),
                     none());
    }
    const auto x = torchlean::reshape(logits_value, shape);
    const auto weights = torchlean::reshape(target_value, shape);
    auto parts = log_softmax(x, axis);
    const auto total = aten<"neg">(aten<"sum">(weighted_terms(x, weights, parts)));
    auto loss = mean ? divide_by_count(total, x.numel() / shape[axis]) : total;
    if (!keep) return product(std::move(loss), none(), none(), none());
    return product(std::move(loss), std::move(parts.logp), std::move(parts.normalizer),
                   std::move(parts.largest));
  });
}

// The logits pullback (bit 0 of `need`) and the target pullback (bit 1), from the forward's
// workspace (`torchlean_cuda_buffer_cross_entropy` with `keep`); an unrequested one is an empty
// buffer. Each is the formula the forward's parts enter, so its words are those of the pullback
// that computes the parts again.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_cross_entropy_bwd(
    b_lean_obj_arg logits, b_lean_obj_arg target, b_lean_obj_arg seed,
    b_lean_obj_arg log_probabilities, b_lean_obj_arg normalizers, b_lean_obj_arg pivots,
    b_lean_obj_arg dimensions, uint32_t axis, uint8_t mean, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_cross_entropy_bwd, logits, target, seed,
                       log_probabilities, normalizers, pivots, dimensions, axis, mean, need);
  return invoke([&] {
    const auto shape = shape_array(dimensions);
    require(axis < shape.size(), "cross_entropy: class axis out of range");
    const auto logits_value = tensor(logits);
    const auto target_value = tensor(target);
    require_size(logits_value, shape);
    require_size(target_value, shape);
    const auto g = checked(seed, {});
    require(logits_value.scalar_type() == target_value.scalar_type() &&
                logits_value.scalar_type() == g.scalar_type(),
            "cross_entropy: dtype mismatch");
    if (element_count(shape) == 0) {
      return product(no_entries(logits_value), no_entries(target_value));
    }
    auto fibers = shape;
    fibers[axis] = 1;
    const LogSoftmax parts{checked(pivots, fibers), checked(normalizers, fibers),
                           checked(log_probabilities, shape)};
    for (const auto* part : {&parts.largest, &parts.normalizer, &parts.logp})
      require(part->scalar_type() == logits_value.scalar_type(),
              "cross_entropy: a workspace buffer of another dtype");
    const auto x = torchlean::reshape(logits_value, shape);
    const auto weights = torchlean::reshape(target_value, shape);
    const auto samples = x.numel() / shape[axis];
    const auto logits_gradient = [&] {
      // ATen's argmax gives the forward's pivot again, the index that `largest` holds the value of.
      const auto pivot = aten<"argmax">(x, axis, true);
      const auto& logp = parts.logp;
      const auto probabilities = math_function<"exp">(logp);
      const auto upstream = aten<"neg">(weights);
      // scatter.src with zeros, as scatter.value with 0 (see log_normalizer).
      const auto others = aten<"scatter.src">(upstream, axis, pivot,
                                              aten<"zeros">(pivot.sizes(), options(upstream)));
      const auto regular = sub(upstream, aten<"mul.Tensor">(
          probabilities, aten<"sum.dim_IntList">(upstream, {axis}, true)));
      const auto diagonal = sub(
          aten<"mul.Tensor">(
              aten<"neg">(math_function<"expm1">(aten<"gather">(logp, axis, pivot))),
              aten<"gather">(upstream, axis, pivot)),
          aten<"mul.Tensor">(aten<"gather">(probabilities, axis, pivot),
                             aten<"sum.dim_IntList">(others, {axis}, true)));
      // Each entry divided once by the number of samples when `mean`, as the spec's pullbacks.
      const auto scattered = aten<"scatter.src">(regular, axis, pivot, diagonal);
      return aten<"mul.Tensor">(mean ? divide_by_count(scattered, samples) : scattered, g);
    };
    const auto target_gradient = [&] {
      const auto targets = aten<"neg">(weighted_terms(x, aten<"expand_as">(g, x), parts));
      return mean ? divide_by_count(targets, samples) : targets;
    };
    return product((need & 1u) ? logits_gradient() : no_entries(logits_value),
                   (need & 2u) ? target_gradient() : no_entries(target_value));
  });
}

}  // namespace torchlean::operators
