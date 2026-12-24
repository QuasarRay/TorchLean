/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Program

/-!
# Pointwise kernels

A pointwise expression computes each output entry from the entries of its tensor inputs at the
output index and from constant inputs, scalars that every entry shares, such as a weight or a
threshold: it reads inputs `0` to `tensors - 1` at the output index and every input from `tensors`
on at index `0` (`Expr.readsPointwise`). Readers that agree there give it the same value
(`Expr.eval_eq_of_readsPointwise`), so a launch whose tensor inputs hold the output's count of
entries reads none of them out of bounds, and a constant input needs one entry only.

`CUDA.emitPointwise` renders such an expression with direct reads and with each constant input
passed by value, as the bits of its word in a kernel argument, so one compiled kernel serves every
value of the constants. It has two entry points. `single` computes one output of `count` entries,
with one pointer argument per tensor input. `parts` computes the outputs of a table of parts in one
launch: part `p` holds its first thread, its length, its output and its tensor inputs, and the
threads from its first to the next part's first compute its entries, those past its length writing
`+0`, the zeros between parts laid out in one buffer. It renders in `Dialect.native`, with
`vendor` set where a function of one scalar that the device's math library
computes (`UnaryOp.isExact` false) runs as that library computes it: the contract of the LibTorch
buffer operations whose formulas pass `vendor` (`TorchLean.LibTorch.Pointwise`).

The statements of the body are those `Kernel.CUDA.Statement.render` writes for the lowered
expression, as in `Kernel.CUDA.emit`, with direct reads. The text around them, the kernel
arguments, the one-element arrays of the constants, the search of the parts table and the store,
is trusted: no theorem relates the whole kernel text to the expression, and
`TorchLeanTest.CUDA.Pointwise` checks its words.
-/

@[expose] public section

namespace TorchLean.Kernel

variable {α : Type}

/-- Whether the index expression `e` is the constant `0`. -/
def Expr.isIndexZero {Γ : List Ty} {t : Ty} : Expr α Γ t → Bool
  | .index i => i == 0
  | _ => false

/-- An index expression that is the constant `0` evaluates to `0`. -/
theorem Expr.eval_of_isIndexZero (arithmetic : Arithmetic α) (read : Reader α) {Γ : List Ty}
    {env : Env α Γ} :
    ∀ e : Expr α Γ .index, e.isIndexZero → e.eval arithmetic read env = .ok 0 := by
  intro e h
  cases e with
  | index i =>
    simp only [isIndexZero, beq_iff_eq] at h
    simp only [Expr.eval, h]
  | _ => simp [isIndexZero] at h

/-- Whether every load of `e` reads an input below `tensors` at the variable at position `k` of the
scope and every other input at index `0`. A kernel body (scope `[.index]`) with
`readsPointwise tensors 0` reads its tensor inputs only at the output index and its constant inputs
only at `0`. -/
def Expr.readsPointwise {Γ : List Ty} {t : Ty} (tensors k : Nat) : Expr α Γ t → Bool
  | .scalar _ | .index _ | .predicate _ | .var _ => true
  | .load operand i => if operand < tensors then i.isVarAt k else i.isIndexZero
  | .binary _ x y => x.readsPointwise tensors k && y.readsPointwise tensors k
  | .neg x | .unary _ x | .test _ x => x.readsPointwise tensors k
  | .fma x y z =>
      x.readsPointwise tensors k && y.readsPointwise tensors k && z.readsPointwise tensors k
  | .indexBinary _ x y => x.readsPointwise tensors k && y.readsPointwise tensors k
  | .compare _ x y => x.readsPointwise tensors k && y.readsPointwise tensors k
  | .indexCompare _ x y => x.readsPointwise tensors k && y.readsPointwise tensors k
  | .cond p yes no =>
      p.readsPointwise tensors k && yes.readsPointwise tensors k && no.readsPointwise tensors k
  | .letIn value body => value.readsPointwise tensors k && body.readsPointwise tensors (k + 1)
  | .fold count initial body =>
      count.readsPointwise tensors k && initial.readsPointwise tensors k &&
        body.readsPointwise tensors (k + 2)

/-- A pointwise expression has the same value under readers that agree on its tensor inputs at
`i`, the value of the variable at position `k`, and on its other inputs at `0`: it reads no other
entry of any input. -/
theorem Expr.eval_eq_of_readsPointwise (arithmetic : Arithmetic α) {read R : Reader α}
    {tensors : Nat} {i : UInt64} (hT : ∀ operand, operand < tensors → R operand i = read operand i)
    (hC : ∀ operand, tensors ≤ operand → R operand 0 = read operand 0)
    {Γ : List Ty} {t : Ty} (e : Expr α Γ t) :
    ∀ {k : Nat}, e.readsPointwise tensors k → ∀ env : Env α Γ,
      (∀ v : Var Γ .index, v.position = k → env.get v = i) →
      e.eval arithmetic R env = e.eval arithmetic read env := by
  induction e with
  | scalar | index | predicate | var => intro _ _ _ _; rfl
  | load operand idx _ =>
    intro k h env hEnv
    simp only [readsPointwise] at h
    by_cases hop : operand < tensors
    · simp only [hop, ↓reduceIte] at h
      simp only [Expr.eval, Expr.eval_of_isVarAt arithmetic R hEnv idx h,
        Expr.eval_of_isVarAt arithmetic read hEnv idx h]
      exact hT operand hop
    · simp only [hop, ↓reduceIte] at h
      simp only [Expr.eval, Expr.eval_of_isIndexZero arithmetic R idx h,
        Expr.eval_of_isIndexZero arithmetic read idx h]
      exact hC operand (Nat.le_of_not_lt hop)
  | binary op x y hx hy =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | neg x hx | unary _ x hx | test _ x hx =>
    intro k h env hEnv
    simp only [readsPointwise] at h
    simp only [Expr.eval, hx h env hEnv]
  | fma x y z hx hy hz =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1.1 env hEnv, hy h.1.2 env hEnv, hz h.2 env hEnv]
  | indexBinary op x y hx hy =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | compare op x y hx hy =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | indexCompare op x y hx hy =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | cond p yes no hp hy hn =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    simp only [Expr.eval, hp h.1.1 env hEnv, hy h.1.2 env hEnv, hn h.2 env hEnv]
  | letIn value body hv hb =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    simp only [Expr.eval, hv h.1 env hEnv]
    cases value.eval arithmetic read env with
    | error => rfl
    | ok x =>
      refine hb h.2 _ fun v hv' => ?_
      cases v with
      | zero => simp [Var.position] at hv'
      | succ v => exact hEnv v (by simpa [Var.position] using hv')
  | fold count initial body hc hi hb =>
    intro k h env hEnv
    simp only [readsPointwise, Bool.and_eq_true] at h
    have hPush : ∀ (n : UInt64) (acc : α), ∀ v : Var _ .index, v.position = k + 2 →
        (Env.push (t := .scalar) acc (Env.push (t := .index) n env)).get v = i := by
      intro n acc v hv'
      cases v with
      | succ v =>
        cases v with
        | zero => simp [Var.position] at hv'
        | succ v => exact hEnv v (by simpa [Var.position] using hv')
    simp only [Expr.eval, hc h.1.1 env hEnv, hi h.1.2 env hEnv]
    have hStep : (fun n acc => body.eval arithmetic R
          (Env.push (t := .scalar) acc (Env.push (t := .index) n env))) =
        (fun n acc => body.eval arithmetic read
          (Env.push (t := .scalar) acc (Env.push (t := .index) n env))) := by
      funext n acc
      exact hb h.2 _ (hPush n acc)
    rw [hStep]

end TorchLean.Kernel

namespace TorchLean.Kernel.CUDA

open Kernel

/-- The two entry points of a pointwise kernel in a native format: `single` over one output and
`parts` over a table of parts (`emitPointwise`). -/
structure PointwiseSource where
  /-- The format of the inputs, the constants and the outputs. -/
  format : Format
  /-- The number of tensor inputs, inputs `0` to `tensors - 1`. -/
  tensors : Nat
  /-- The number of constant inputs, inputs `tensors` to `tensors + constants - 1`. -/
  constants : Nat
  /-- The kernel over one output: arguments `input0` to `input{tensors - 1}`, `output`, `count`
  and `word0` to `word{constants - 1}`. -/
  single : String
  /-- The kernel over a table of parts: arguments `parts`, the number of parts `count`, the number
  of threads `total` and the words of the constants. Part `p` is `tensors + 3` words of the table
  from `parts + p * (tensors + 3)`: its first thread, its length, its output and its tensor inputs,
  the first threads increasing from `0`. -/
  parts : String
  deriving Repr

/-- The declaration of constant input `operand`, the one-element array of the scalar whose word
kernel argument `word{j}` carries. -/
def constantDeclaration (format : Format) (operand j : Nat) : String :=
  let value := match format with
    | .binary32 => s!"__uint_as_float((unsigned int)word{j})"
    | .binary64 => s!"__longlong_as_double((long long)word{j})"
  s!"const {format.typeName} input{operand}[1] = \{{value}};\n"

/-- The pointwise kernel of `expr` over `tensors` tensor inputs and `constants` constant inputs in
`format` (`PointwiseSource`). It fails unless the expression reads its tensor inputs only at the
output index and its constant inputs only at `0` (`Expr.readsPointwise`) and reads no input past
them, or when a literal or an operation has no rendering in the format. Reads are direct, which a
launch over tensor inputs of the output's count of entries keeps in bounds. It renders in
`Dialect.native`, which refuses a function of the device's math library unless `vendor` is set,
and with it an exponential is the device's. -/
def emitPointwise {α : Type} (format : Format) (bits : α → UInt64) (tensors constants : Nat)
    (expr : Expr α [.index] .scalar) (vendor : Bool := false) :
    Except String PointwiseSource := do
  unless expr.readsPointwise tensors 0 do
    throw "kernel: a pointwise kernel reads its tensor inputs at the output index and its \
      constants at 0"
  unless expr.isWithinInputBound (tensors + constants) do
    throw s!"kernel: the expression reads an input past its {tensors + constants} inputs"
  let ((statement, result), _) := (lower Names.output (Target.lower expr)).run 0
  let dialect := Dialect.native format bits vendor
  let body ← Statement.render dialect (tensors + constants) statement .direct
  let scalar := format.typeName
  let words := (List.range constants).map fun j => s!"unsigned long long word{j}"
  let declarations := String.join <|
    (List.range constants).map fun j => constantDeclaration format (tensors + j) j
  let store := s!"output[index] = {result.render};\n}\n"
  let single := "extern \"C\" __global__ void torchlean_kernel(" ++
    String.intercalate ", " ((List.range tensors).map (fun i => s!"const {scalar}* input{i}") ++
      [s!"{scalar}* output", "unsigned long long count"] ++ words) ++ ") {\n" ++
    "unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n" ++
    "if (index >= count) return;\n" ++ declarations ++ body ++ store
  let width := s!"{tensors + 3}ULL"
  let zero := match format with
    | .binary32 => Literal.render (.binary32 0)
    | .binary64 => Literal.render (.binary64 0)
  let inputs := String.join <| (List.range tensors).map fun i =>
    s!"const {scalar}* input{i} = (const {scalar}*)part[{i + 3}];\n"
  let parts := "extern \"C\" __global__ void torchlean_kernel(" ++
    String.intercalate ", " (["const unsigned long long* parts", "unsigned long long count",
      "unsigned long long total"] ++ words) ++ ") {\n" ++
    "unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n" ++
    "if (global >= total) return;\n" ++
    "unsigned long long low = 0ULL;\nunsigned long long high = count;\n" ++
    "while (high - low > 1ULL) {\n" ++
    "unsigned long long middle = low + (high - low) / 2ULL;\n" ++
    s!"if (parts[middle * {width}] <= global) low = middle; else high = middle;\n" ++ "}\n" ++
    s!"const unsigned long long* part = parts + low * {width};\n" ++
    "unsigned long long index = global - part[0];\n" ++
    s!"{scalar}* output = ({scalar}*)part[2];\n" ++
    s!"if (index >= part[1]) \{\noutput[index] = {zero};\nreturn;\n}\n" ++
    inputs ++ declarations ++ body ++ store
  return { format, tensors, constants, single, parts }

end TorchLean.Kernel.CUDA
