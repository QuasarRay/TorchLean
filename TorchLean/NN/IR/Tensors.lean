/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Json
public import TorchLean.NN.IR.Program
public import TorchLean.NN.Checkpoint.Safetensors
public import TorchLean.Tensor.Bytes
public import Std.Data.HashMap.Basic

/-!
# The tensors of a capture document

A capture document keeps every tensor as its words: each element's bit pattern as an unsigned
natural number, in row-major order (`Program.PortType.decode` reads them). In a document of version
1 each tensor is a JSON array of its words. In a document of version 2 (`documentVersion`) the JSON
keeps the structure, names and types, its `"tensors"` member names a safetensors file beside it,
and each tensor may instead be the name of an entry of that file, whose bytes are its words, each
little-endian in the bytes of one element of the entry's dtype. The PyTorch, JAX, StableHLO and ONNX
captures write version 2, and every reader reads both forms.

The document declares the element type and shape of every tensor, and the header of the file gives
those of every entry. `Tensors.entry` reads an entry only at a type it holds (`holds`): the entry's
dtype is the one of the declared element type, or the unsigned integer of its width, and its shape
is the declared one, or flat. A binary32 constant named by an entry of another width, of 32-bit
integers or of another shape is refused.

`Tensors` holds the entries of the file by name, read by the proven safetensors reader
(`Checkpoint.Safetensors.decode`), and `Tensors.words` reads the words of a tensor in either form:
an array with `Json.nats`, an entry name with `wordsOfBytes`. The two forms give the same words:
`Tensors.words_toJson` reads the array of words `ws` as `ws`, and `Tensors.words_entry` reads an
entry whose bytes are the little-endian words `ws` (`Bytes.pushWords`) as `ws` too
(`wordsOfBytes_pushWords`). Compiled code reads each word through a machine word
(`Bytes.wordFromLE_eq_wordFromLEFast`).

`checkVersion` reads the version of a document and refuses one above `documentVersion`; every loader
of a document runs it. `Tensors.ofDocument` reads the tensors of a document from the bytes of its
file. `readDocument` reads a document and the file beside it, and the native Python call passes the
same bytes from memory.
-/

@[expose] public section

namespace TorchLean.IR

open Lean
open TorchLean.Checkpoint.Safetensors (Entry File)

/-- The version of the capture documents whose tensors may be entries of a safetensors file beside
the JSON. A document without `"version"` is of version 1, whose tensors are arrays of words. -/
def documentVersion : Nat := 2

/-- The version of a capture document, its `"version"` or 1 where it has none, refused outside
`1, ..., documentVersion`. -/
def checkVersion (document : Json) : Except String Nat := do
  let version ← match document.getObjVal? "version" with
    | .ok json => TorchLean.Json.nat "document.version" json
    | .error _ => pure 1
  unless 1 ≤ version ∧ version ≤ documentVersion do
    throw s!"a capture document of version {version}; this checker reads versions 1 to \
      {documentVersion}"
  pure version

/-- Whether the elements of the safetensors dtype `d` are the words of the element type `e`: `d` is
the dtype of `e` (`BOOL`, the integer type of its sign and width, or the dtype of its binary format,
`DType.format?`), or the unsigned integer of the whole bytes that a word of `e` takes. The
components of index tuples, which have no element type (`none`), are `U64`. No dtype holds an
element type without words (`Reference.wordBound`). -/
def dtypeHolds (d : Checkpoint.Safetensors.DType) (e : Option DType) : Bool :=
  let unsigned (width : Nat) : Bool := d.signed? == some false && d.bits == 8 * ((width + 7) / 8)
  match e with
  | none => d == .u64
  | some .bool => d == .bool || unsigned 1
  | some (.integer signed (some width)) =>
      d.signed? == some signed && d.bits == width || unsigned width
  | some (.binary format) => d.format? == some format || unsigned format.bitWidth
  | _ => false

/-- Whether an entry of a tensors file holds a tensor of the type `t`: its dtype holds the element
type (`dtypeHolds`), and its shape is the shape of `t`, with the components of an index tuple as the
last axis, or flat. Whether a flat entry has the words of the shape is the check of the words at `t`
(`Program.PortType.decode`). -/
def holds (e : Entry) (t : Program.PortType) : Bool :=
  let shape := match t.port.kind with
    | .index bounds => t.port.shape ++ [bounds.length]
    | _ => t.port.shape
  dtypeHolds e.dtype t.dtype? && (e.shape == shape || e.shape.length == 1)

/-- A word of a dtype that holds an element type has at least one byte. -/
theorem dtypeHolds_pos {d : Checkpoint.Safetensors.DType} {e : Option DType}
    (h : dtypeHolds d e = true) : 0 < d.bits / 8 := by
  cases d <;> first
    | decide
    | (rcases e with _ | (_ | _ | ⟨_, _ | _⟩ | _ | _ | _ | _ | _ | _ | _) <;>
        simp [dtypeHolds, Checkpoint.Safetensors.DType.signed?,
          Checkpoint.Safetensors.DType.format?] at h)

/-- The words of `data`, little-endian words of `width` bytes one after another: word `i` is the
word at byte `width * i` (`Bytes.wordFromLE`), and there are `data.size / width` of them. -/
def wordsOfBytes (width : Nat) (data : ByteArray) : Array Nat :=
  Array.ofFn (n := data.size / width) fun i => Bytes.wordFromLE data (width * i) width

/-- **Little-endian bytes decode to their words**: the words of the bytes `Bytes.pushWords` writes
for words `ws` of `width` bytes each are `ws`. -/
theorem wordsOfBytes_pushWords {width : Nat} (hw : 0 < width) (ws : Array Nat)
    (h : ∀ w ∈ ws, w < 256 ^ width) :
    wordsOfBytes width (Bytes.pushWords .empty width id ws) = ws := by
  have hsize : (Bytes.pushWords .empty width id ws).size / width = ws.size := by
    rw [Bytes.size_pushWords, ByteArray.size_empty, Nat.zero_add, Nat.mul_div_cancel_left _ hw]
  apply Array.ext
  · simp only [wordsOfBytes, Array.size_ofFn, hsize]
  · intro i h₁ h₂
    simp only [wordsOfBytes, Array.getElem_ofFn]
    have := Bytes.wordFromLE_pushWords ByteArray.empty width id ws h₂
    rw [ByteArray.size_empty, Nat.zero_add] at this
    rw [this, id, Nat.mod_eq_of_lt (h _ (Array.getElem_mem h₂))]

/-- The tensors of a capture document beside its JSON: the entries of its safetensors file, by
name. A document whose tensors are arrays of words has none. -/
structure Tensors where
  /-- The entries of the file, by name. -/
  entries : Std.HashMap String Entry := {}

instance : EmptyCollection Tensors := ⟨{}⟩

instance : Inhabited Tensors := ⟨∅⟩

namespace Tensors

/-- The tensors of a safetensors file, its entries by name. -/
def ofFile (f : File) : Tensors := ⟨Std.HashMap.ofList (f.entries.map fun e => (e.name, e))⟩

/-- The tensors of the safetensors file `bytes`, read by `Checkpoint.Safetensors.decode`. -/
def ofBytes (bytes : ByteArray) : Except String Tensors :=
  ofFile <$> Checkpoint.Safetensors.decode bytes

/-- The entry `name` of `tensors`, read as a tensor of the type `t`: refused where there is none,
and where its dtype and shape are not of `t` (`holds`). `ctx` names the field in errors. -/
def entry (tensors : Tensors) (ctx : String) (t : Program.PortType) (name : String) :
    Except String Entry := do
  let some e := tensors.entries[name]?
    | throw s!"JSON: {ctx}: no tensor {name} in the document's tensors file"
  unless holds e t do
    throw s!"JSON: {ctx}: the tensor {name} is {e.dtype.name} {e.shape}, which holds no \
      {t.describe}"
  pure e

/-- The words of a tensor of the type `t` of a capture document, in either form: a JSON array of
words (`Json.nats`), or the name of an entry of `tensors` that holds `t` (`entry`), whose bytes are
its words, little-endian in the bytes of one element of the entry's dtype (`wordsOfBytes`). `ctx`
names the field in errors. -/
def words (tensors : Tensors) (ctx : String) (t : Program.PortType) :
    Json → Except String (Array Nat)
  | .str name => do
      let e ← tensors.entry ctx t name
      pure (wordsOfBytes (e.dtype.bits / 8) e.data)
  | json => TorchLean.Json.nats ctx json

/-- An array of words reads as its words, whatever the tensors. -/
theorem words_toJson (tensors : Tensors) (ctx : String) (t : Program.PortType) (l : List Nat) :
    tensors.words ctx t (toJson l) = .ok l.toArray := by
  have h : toJson l = Json.arr (l.map toJson).toArray := TorchLean.Json.toJson_list l
  rw [h]
  show TorchLean.Json.nats ctx (Json.arr _) = _
  rw [← h]
  exact TorchLean.Json.nats_toJson ctx l

/-- **An entry reads as the words its bytes were written from**: the entry `name` of `tensors`,
which holds the type `t` and whose bytes are the little-endian words `ws` of the width of its dtype
(`Bytes.pushWords`), reads as `ws`, the words of the JSON form (`words_toJson`). -/
theorem words_entry {tensors : Tensors} {ctx name : String} {t : Program.PortType} {e : Entry}
    {ws : Array Nat} (he : tensors.entries[name]? = some e) (ht : holds e t = true)
    (hdata : e.data = Bytes.pushWords .empty (e.dtype.bits / 8) id ws)
    (hws : ∀ w ∈ ws, w < 256 ^ (e.dtype.bits / 8)) :
    tensors.words ctx t (.str name) = .ok ws := by
  have hw : 0 < e.dtype.bits / 8 := dtypeHolds_pos (Bool.and_eq_true_iff.1 ht).1
  have hread : tensors.entry ctx t name = .ok e := by simp [entry, he, ht, pure, Except.pure]
  simp only [words, hread, bind, Except.bind]
  rw [hdata, wordsOfBytes_pushWords hw ws hws]
  rfl

/-- The tensors of the capture document `document`, whose tensors file has the bytes `bytes?` where
it names one: none where its `"tensors"` member names no file, and the entries of `bytes`
(`ofBytes`) where it does. A version that `checkVersion` refuses, a tensors file in a document of
version 1, and a tensors file named but not given are refused. -/
def ofDocument (document : Json) (bytes? : Option ByteArray) : Except String Tensors := do
  let version ← checkVersion document
  match document.getObjVal? "tensors", bytes? with
  | .error _, _ => pure ∅
  | .ok json, bytes? => do
      unless 2 ≤ version do
        throw s!"a capture document of version {version} has no tensors file"
      let some bytes := bytes?
        | throw s!"the document's tensors file {json.compress} was not given"
      (ofBytes bytes).mapError (s!"the document's tensors file {json.compress}: " ++ ·)

end Tensors

/-- The capture document at `path` and its tensors: its JSON (`Json.readFile`) and, where its
`"tensors"` member names a file, the entries of that file in the directory of the document
(`Tensors.ofDocument`). The name is a file name without a directory. -/
def readDocument (path : System.FilePath) : IO (Json × Tensors) := do
  let document ← TorchLean.Json.readFile path
  let bytes? ← match document.getObjVal? "tensors" with
    | .error _ => pure none
    | .ok (.str name) => do
        unless name ≠ "" ∧ name ≠ "." ∧ name ≠ ".." ∧ !name.contains '/' ∧
            !name.contains '\\' do
          throw <| IO.userError s!"{path}: the tensors file {name} is not a file name"
        pure (some (← IO.FS.readBinFile ((path.parent.getD ".") / name)))
    | .ok json =>
        throw (IO.userError s!"{path}: \"tensors\" names a file beside the document, not \
          {json.compress}")
  let tensors ← IO.ofExcept ((Tensors.ofDocument document bytes?).mapError (s!"{path}: " ++ ·))
  pure (document, tensors)

end TorchLean.IR
