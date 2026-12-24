import VersoManual
import TorchLeanBlueprint.Roles

open Verso.Genre Manual

/-! Guide page: kernels that refine a spec, hardware arithmetic against IEEE 754, black-box runs
checked with a witness, and how the kernels of another library plug in. -/

#doc (Manual) "Kernels and Runs" =>
%%%
tag := "specs-kernels"
file := "Kernels-and-Runs"
%%%

A spec is proved about the program once, and every implementation shows only that it refines the
spec: by a proof, by a certificate a checker accepts, or by a check of each run.

# A Kernel That Refines a Spec
%%%
tag := "specs-kernels-blocked"
%%%

FloatLib's blocked kernel of a matrix product adds each dot product in blocks of 32, a chain of
fused multiply-adds from zero in each block and then the block partials from left to right. With
IEEE 754 arithmetic that fixes every bit of every entry. The point is the order and the fused
products, so the specs set `sum_order` and `fma`:

```specSource "TorchLeanSpecExamples/BlockedKernel.lean"
/-- The kernel returns what the product's spec allows at its order with products fused, at every
format and size (`OpKernel.blockedFma_honors`), so it is a kernel of `matmul`. -/
@[kernel matmul]
instance (f : FloatFormat) (m n p : Nat) : (fmaMatmul f m n p).Honors :=
  OpKernel.blockedFma_honors (by decide) f _ rfl (List.cons_ne_nil _ _) rfl rfl
    (opProgram_matrixProduct_check f m n p)
    (by rintro q hq; fin_cases hq <;> exact ⟨(default : Tensor (IR.Binary.Scalar f) _)⟩)
    (fun _ vs hvs => ⟨_, Op.invokeAt_eq_ok_iff.2 ⟨vs, _, rfl, hvs,
      Op.rule?_matmul_matrix _ _ _ _ _, rfl, rfl⟩⟩)

/-- Every matrix product of `n` terms per entry in the tree of FloatLib's blocked kernel, products
fused into the additions that take them. -/
spec FmaBlocks (n : Nat) where
  for every matmul:
    sum_order = tree (blockedFmaTree 32 n)
    require fma

/-- **FloatLib's blocked kernel refines `FmaBlocks 100`**, at every format and every `m` and `p`. -/
theorem fma_ok (f : FloatFormat) (m p : Nat) : (fmaMatmul f m 100 p) refines FmaBlocks 100 :=
  (fmaMatmul f m 100 p).refined

/-- Every matrix product in any order, products fused or not. -/
spec AnyOrder where
  for every matmul:
    sum_order = any
    allow fma

/-- **FloatLib's blocked kernel refines `AnyOrder`**, at every format and size. -/
theorem fma_any (f : FloatFormat) (m n p : Nat) : (fmaMatmul f m n p) refines AnyOrder :=
  (fmaMatmul f m n p).refined
```

`@[kernel matmul]` is TorchLean's: it registers the kernel for the backend `lean`, on the proof
that the kernel computes what the operator allows at its order with products fused. That proof is
`OpKernel.blockedFma_honors`, once for every width, format and dot-product operator, and it mentions
no spec. Both refinements follow from it. `Rounded`, the same tree with every product rounded,
admits no choice the kernel claims, so that refinement is not shown. On CUDA, TorchLean's
reproducible product computes the same tree (`Kernel.Matmul.source_refines_spec`, proved for its
source).

This one takes no step of a run, though. A run's record names the order of each sum, and it can't
name the tree of a kernel that fuses its products, so `run` leaves such a kernel to its theorems and
`#explain` says so.

`run` and `#explain` pick, at every step, a kernel whose claimed choice the step's settings admit.
On `lean` those are the registered kernels and then TorchLean's evaluator. Within a table, proved
kernels come first, then kernels proved for a Lean model of them with the agreement checked on
fixtures, then kernels checked on each run. LibTorch's deterministic CUDA sum is of the second
kind. `LibTorch.reduceSumTree` is TorchLean's model of it, and
`LibTorch.reduceSumTree_mem_allowed` proves the model's result one that `Op.reduce .sum` allows in
the orders `anyStart` admits. That the native sum agrees with the model is checked on fixtures,
not proved.

# Hardware Arithmetic
%%%
tag := "specs-kernels-hardware"
%%%

GPUs and CPUs can flush subnormal numbers to zero. On FloatLib's own target three specs say which
arithmetic an implementation may be:

```specSource "TorchLeanSpecExamples/HardwareProfile.lean"
/-- IEEE 754: subnormal results and operands kept, gradual underflow. -/
spec Ieee where
  forbid flush_denormals

/-- Flush-to-zero hardware: subnormal results flushed to zero, subnormal operands read as zero. -/
spec Hardware where
  require flush_denormals

/-- An implementation may flush subnormals or keep them. -/
spec Either where
  allow flush_denormals

/-- **`Hardware` does not refine `Ieee`** on one binary32 fused multiply-add: at the largest
subnormal `c = 2^-126 - 2^-149`, `0 * 0 + c` with `c` read as zero is `0`, and IEEE 754 allows only
`c`. -/
theorem hardware_not_ieee :
    ¬ Refines Eq Eq (Hardware.completed fma32) (Ieee.completed fma32) :=
  not_completed_refines_of_contractAt? (cS := contract .nearest 0 true false)
    (cT := contract .nearest 0 false false) (x := probeTuple b32 .fma 2)
    (by decide +kernel) (by decide +kernel) (Description.guard_of_settings (by decide +kernel) _)
    (by decide +kernel)
```

At the operands `0`, `0` and the largest subnormal `c`, flushing reads `c` as zero and allows `0`,
and IEEE 754 allows only `c`, so `Hardware` does not refine `Ieee`. Both refine `Either`.
{specLib "Repos/FloatLib/README.md"}[SpecLib's `Repos/FloatLib`] has the commands behind this.

# A Black-Box Run
%%%
tag := "specs-kernels-blackbox"
%%%

`run rowSums under Free on xla x` ran a sum of each row of a `4 × 64` binary32 matrix once on
XLA's CPU backend:

```specSource "TorchLeanSpecExamples/BlackBox.lean"
/-- TorchLean's arithmetic, every sum in any order. -/
spec Free extends strict where
  sum_order = any
```

XLA adds in its own order, so its outputs are not the left fold's. The run recovered XLA's tree
from its compiled code of the sum (`TorchLean.Reveal`) and recorded it as the witness. With it,
`check` recomputes every row along that tree from the recorded operands and finds the recorded
outputs, so the run is one `Free` allows. An altered operand, output or tree fails. Without the
witness the check can only show each row within the family bound of its exact sum, and says so.

# Kernels From Another Library
%%%
tag := "specs-kernels-verifiers"
%%%

A library of verified kernels plugs into TorchLean from its own repository, and nothing in TorchLean
names it. There are two ways in, by where its kernels run:

* A kernel written in Lean, at a FloatLib binary format, registers with `@[kernel op]` on the proof
  that it honors the choice it claims (`OpKernel.Honors`), or with `@[kernel op, checked]` without
  one, and then every run that uses it is checked. The backend `lean` runs it.
* A kernel that runs on a device comes with a backend, an instance of `Runs` with its own name after
  `on`. Its kernel table (`Backend.KernelTable`) says of each kernel the choices it honors and what
  backs that: a proof, a proof about a Lean model of it, or a check of each run. That is how `cuda`
  and `xla` are written, and how a verifier of PTX kernels or a vendor's model of its own chip would
  be.

Where the kernels work on flat buffers, `Layout.Stands` says once which buffer holds which tensor.
`#explain` then shows which kernel each step takes and why.
{src "docs/IR.md"}[Runs under settings] has the registry and the backends, and
{specLib "Repos/TorchLean/docs/EXTENDING.md"}[Extending the specs] shows how such a library adds
words of its own.

# Other Languages
%%%
tag := "specs-kernels-languages"
%%%

Producers in other languages meet a spec the same way: a capture document with its witness,
checked by `torchlean_check` (see {src "docs/FRONTEND.md"}[`docs/FRONTEND.md`]). Rust code
translated by Charon and Aeneas is read as a Lean function, `rust_reads f`, whose `f.spec` returns
`none` when the Rust function panics, overflows, reads out of bounds or does not terminate. So a
reading on its own promises no run: a function that always panics reads as `fun _ => none`. A claim
that it returns adds the theorem that the reading is `some` on the assumed inputs, and
`refines_of_isSome` makes the two a refinement that does
({src "languages/rust/README.md"}[the Rust bridge]).
