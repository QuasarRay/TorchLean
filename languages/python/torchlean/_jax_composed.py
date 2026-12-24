"""The primitives that JAX defines by functions of other primitives.

XLA has no instruction for ``fmuladd``, ``polynomial``, ``one_minus_square``, IEEE 754-2019's
functions of half turns (``sinpi``, ``atan2pi`` and the others), ``exp2m1`` and ``log2p1``, nor for
``select_n`` among more than two cases. JAX lowers each to a function of its other primitives, and
the importer reads it as that function, traced and imported in the primitive's place
(``torchlean.jaxpr``'s ``_Builder.lowered``), so each of its steps is an IR operation with that
operation's rounding:

- ``fmuladd(x, y, z)`` is ``fma(x, y, z)``, for the types other than binary32 and binary64 in
  binary32 with one rounding to their type, as JAX lowers it on a CPU. JAX documents that whether
  the product is rounded, and whether a narrow type is computed in binary32, is the
  implementation's choice, so this is one of the results it allows on every platform;
- ``polynomial(x, c0, ..., cn)`` is Horner's rule from ``cn``, each step a ``fmuladd`` for real
  floating operands and a product and a sum for others, in a loop where there are more than
  ``unroll`` coefficients (8 without it), the first step from zero (``polynomial_lower``);
- ``one_minus_square(x)`` is ``(1 + x) * (1 - x)``;
- the functions of half turns, ``exp2m1`` and ``log2p1`` are JAX's reductions and polynomials
  (``jax/_src/lax/trig.py`` and ``exp_log.py``), in binary32 with one rounding to the type of the
  result for the types other than binary32 and binary64;
- ``select_n`` of an integer ``which`` compares it with the middle case's index and selects a half
  of the cases, down to one case (``_select_hlo_lowering``). JAX leaves the case that an index
  outside them selects to the implementation; there this gives the first or the last one.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from ._jax_reference import private

# The functions of JAX's modules in jax._src.lax that the primitives are lowered to: at binary32
# and binary64, and, where the function in binary32 for the narrower types is another one, that one.
_FUNCTIONS = {name: ("trig", f"_{name}_impl")
              for name in ("sinpi", "cospi", "tanpi", "asinpi", "acospi", "atanpi", "atan2pi")}
_FUNCTIONS |= {name: ("exp_log", f"_{name}_impl", f"_{name}_narrow_f32")
               for name in ("exp2m1", "log2p1")}


def _widened(function: Callable[..., Any], narrow: Callable[..., Any]) -> Callable[..., Any]:
    """``function`` of binary32 or binary64 operands, and of others ``narrow`` of them in binary32,
    rounded once to their type."""
    convert = jax.lax.convert_element_type

    def widened(*operands: Any) -> Any:
        operands = jnp.broadcast_arrays(*operands)
        dtype = operands[0].dtype
        if dtype in (np.float32, np.float64):
            return function(*operands)
        return convert(narrow(*(convert(x, np.float32) for x in operands)), dtype)
    return widened


def _selected(which: Any, *cases: Any) -> Any:
    """``select_n`` of an integer ``which``."""
    which = jax.lax.broadcast_in_dim(which, cases[0].shape, tuple(range(which.ndim)))

    def select(start: int, cases: tuple[Any, ...]) -> Any:
        if len(cases) == 1:
            return cases[0]
        middle = len(cases) // 2
        return jax.lax.select(which < jax.lax.full_like(which, start + middle),
                              select(start, cases[:middle]), select(start + middle, cases[middle:]))
    return select(0, cases)


def lowering(equation: Any) -> Callable[..., Any] | None:
    """The function of its operands that JAX lowers ``equation`` to, or None where the importer
    reads its primitive as an operation."""
    name = equation.primitive.name
    if name == "polynomial":
        return lambda *operands: private("jax._src.lax.lax", "polynomial_lower")(
            *operands, **equation.params)
    if name == "one_minus_square":
        return lambda x: (jax.lax.full_like(x, 1) + x) * (jax.lax.full_like(x, 1) - x)
    if name == "fmuladd":
        return _widened(jax.lax.fma, jax.lax.fma)
    if name in _FUNCTIONS:
        module, *functions = _FUNCTIONS[name]
        functions = [private(f"jax._src.lax.{module}", function) for function in functions]
        return _widened(functions[0], functions[-1])
    if name == "select_n" and equation.invars[0].aval.dtype != np.bool_:
        return _selected
    return None
