// Shared operation list for the LibTorch exports and builds without LibTorch.
// Intentionally included more than once, with the signature macros defined by the caller.

TORCHLEAN_UNARY_EXPORT(abs, aten<"abs">(x))
TORCHLEAN_UNARY_EXPORT(sqrt, math_function<"sqrt">(x))
TORCHLEAN_UNARY_EXPORT(sqrt_clamp_negative, selected_sqrt(x))
TORCHLEAN_UNARY_EXPORT(exp, math_function<"exp">(x))
TORCHLEAN_UNARY_EXPORT(expm1, math_function<"expm1">(x))
TORCHLEAN_UNARY_EXPORT(sin, math_function<"sin">(x))
TORCHLEAN_UNARY_EXPORT(cos, math_function<"cos">(x))
TORCHLEAN_UNARY_EXPORT(sinh, math_function<"sinh">(x))
TORCHLEAN_UNARY_EXPORT(cosh, math_function<"cosh">(x))
TORCHLEAN_UNARY_EXPORT(log, math_function<"log">(x))
TORCHLEAN_UNARY_EXPORT(log1p, math_function<"log1p">(x))
TORCHLEAN_UNARY_EXPORT(inv, aten<"reciprocal">(x))
TORCHLEAN_UNARY_EXPORT(relu, selected_relu(x))
TORCHLEAN_UNARY_EXPORT(sigmoid, formula_of(pointwise::sigmoid, {x}))
TORCHLEAN_UNARY_EXPORT(silu, staged_silu(x))
TORCHLEAN_UNARY_EXPORT(tanh, math_function<"tanh">(x))
TORCHLEAN_UNARY_EXPORT(gelu, staged_gelu(x))
// The device's error function, not FloatLib's correctly rounded one.
TORCHLEAN_UNARY_EXPORT(erf, math_function<"erf">(x))

TORCHLEAN_BINARY_EXPORT(max, buffer_maximum(a, b))
TORCHLEAN_BINARY_EXPORT(min, buffer_minimum(a, b))
// Context.fmax and fmin at Float32 and Float (`number_maximum`, `number_minimum`).
TORCHLEAN_BINARY_EXPORT(fmax, number_maximum(a, b))
TORCHLEAN_BINARY_EXPORT(fmin, number_minimum(a, b))
TORCHLEAN_BINARY_EXPORT(div, aten<"div.Tensor">(a, b))
TORCHLEAN_UNARY_EXPORT(neg, aten<"neg">(x))
TORCHLEAN_BINARY_EXPORT(add, add(a, b))
TORCHLEAN_BINARY_EXPORT(sub, sub(a, b))
TORCHLEAN_BINARY_EXPORT(mul, aten<"mul.Tensor">(a, b))
TORCHLEAN_BINARY_EXPORT(pow, math_function<"pow">(a, b))
// Ordered comparisons as 1 or 0 in the operands' dtype: 0 where an operand is a NaN.
TORCHLEAN_BINARY_EXPORT(lt, formula_of(pointwise::lt, {a, b}))
TORCHLEAN_BINARY_EXPORT(le, formula_of(pointwise::le, {a, b}))
TORCHLEAN_BINARY_EXPORT(gt, formula_of(pointwise::gt, {a, b}))
TORCHLEAN_BINARY_EXPORT(ge, formula_of(pointwise::ge, {a, b}))
// IEEE 754 equality and its negation as 1 or 0 in the operands' dtype: a NaN equals nothing, and
// the two zeros are equal.
TORCHLEAN_BINARY_EXPORT(eq, formula_of(pointwise::eq, {a, b}))
TORCHLEAN_BINARY_EXPORT(ne, formula_of(pointwise::ne, {a, b}))
// The classifications of each entry as 1 or 0 in its dtype.
TORCHLEAN_UNARY_EXPORT(isnan, formula_of(pointwise::isnan, {x}))
TORCHLEAN_UNARY_EXPORT(isinf, formula_of(pointwise::isinf, {x}))
TORCHLEAN_UNARY_EXPORT(isfinite, formula_of(pointwise::isfinite, {x}))
TORCHLEAN_BINARY_EXPORT(mask, formula_of(pointwise::mask, {a, b}))
TORCHLEAN_TERNARY_EXPORT(select, formula_of(pointwise::select, {a, b, c}))

TORCHLEAN_UNARY_SCALAR_EXPORT(scale, aten<"mul.Tensor">(x, scalar_for(x, scalar)))
TORCHLEAN_BINARY_SCALAR_EXPORT(axpy, axpy(a, b, scalar))
TORCHLEAN_BINARY_SCALAR_EXPORT(mean_update, mean_update(a, b, scalar))
TORCHLEAN_BINARY_SCALAR_EXPORT(scaled_prod_exp,
    formula_of(pointwise::scaled_prod_exp, {a, b}, {scalar}))
// Huber.term at each prediction and target, and the slope of Tensor.huberLossBackward at each
// difference, with the threshold rounded to the buffers' dtype.
TORCHLEAN_BINARY_SCALAR_EXPORT(huber_terms, huber_terms(a, b, scalar))
TORCHLEAN_UNARY_SCALAR_EXPORT(huber_slope, huber_slope(x, scalar))

// The zero factor of Activation.reluDeriv x * g gives -0 at a negative g and a NaN at a
// nonfinite one.
TORCHLEAN_VJP_EXPORT(relu, formula_of(pointwise::relu_bwd, {x, g}))
TORCHLEAN_VJP_EXPORT(sigmoid, activation_backward(x, g, false))
TORCHLEAN_VJP_EXPORT(tanh, activation_backward(x, g, true))
TORCHLEAN_VJP_EXPORT(gelu, staged_gelu_backward(x, g))
TORCHLEAN_VJP_EXPORT(silu, staged_silu_backward(x, g))
// g / (2 |sqrt x|) in one division: +inf times g at either zero, a NaN below zero and at a NaN.
TORCHLEAN_VJP_EXPORT(sqrt, formula_of(pointwise::sqrt_bwd, {x, g}))

TORCHLEAN_UNARY_EXPORT(reduce_sum, reduce_sum(x))
