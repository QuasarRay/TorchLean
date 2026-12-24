//! Check a run computed in Rust against TorchLean.
//!
//! A run is a program, its arguments and the outputs it produced. This crate writes the three as
//! one TorchLean capture document (`docs/IR.md`, "Capture documents"): the program as a typed
//! artifact of TorchLean's operators, and each tensor by element type, shape and the interchange
//! word of every entry, so no value goes through a decimal number. TorchLean's checker,
//! `torchlean_check`, loads the program, runs it on its reference runtime and compares the outputs.
//! With the request `certify`, a pass means that the outputs are ones the program allows
//! (`Witness.checkDocument_sound`).
//!
//! The operators come from Lean's op schema (`torchlean_check --op-schema`), the table every
//! frontend reads: [`Schema::record`] takes an operator's tag and its binders by name and returns
//! the record Lean decodes, so every operator of the table is available with no code per operator.
//! The checker reads everything this crate writes, and trusts none of it.
//!
//! ```no_run
//! use torchlean_check::{Capture, Checker, Dtype, Field, Program, Tensor};
//!
//! let checker = Checker::new("torchlean_check");
//! let schema = checker.schema()?;
//! let x = [1.0f32, -2.0];
//! let mut program = Program::new();
//! let input = program.input(0, &Dtype::float32(), &[2]);
//! let relu = program.op(&schema.record("relu", &[("s", Field::Shape(vec![2]))])?, &[input],
//!     Some(&Dtype::float32()));
//! program.output(relu);
//! let y: Vec<f32> = x.iter().map(|&v| if v == 0.0 { 0.0 } else { v.max(0.0) }).collect();
//! let capture = Capture {
//!     program,
//!     arguments: vec![Tensor::new(&[2], &x)],
//!     outputs: vec![Tensor::new(&[2], &y)],
//! };
//! capture.write("relu.json".as_ref())?;
//! assert!(checker.check("relu.json".as_ref(), &["certify"])?.ok);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod json;

use json::Json;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// What went wrong: a binder of the wrong kind, a malformed tensor, a checker that failed to run.
#[derive(Clone, Debug, PartialEq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

fn error<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error(message.into()))
}

/// How a binary format encodes its special values (FloatLib's `FloatFormat.Encoding`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// IEEE 754: infinities and NaNs at the largest exponent.
    Ieee,
    /// No infinities, NaN at the largest magnitudes.
    FiniteMaxNaN,
    /// No infinities, one zero, NaN at the negative zero.
    FiniteUnsignedZero,
    /// Only finite values.
    Finite,
}

/// An element type, in the JSON TorchLean reads (`TorchLean.IR.DType`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// A binary floating-point format of any widths, bias and encoding.
    Binary {
        /// The width of the exponent.
        exponent_bits: u32,
        /// The width of the fraction.
        fraction_bits: u32,
        /// The exponent bias.
        bias: u32,
        /// The encoding of the special values.
        encoding: Encoding,
    },
    /// A signed or unsigned integer of `width` bits.
    Integer {
        /// Whether the integer is signed.
        signed: bool,
        /// Its width in bits.
        width: u32,
    },
    /// A Boolean.
    Bool,
}

impl Dtype {
    fn ieee(exponent_bits: u32, fraction_bits: u32) -> Dtype {
        Dtype::Binary {
            exponent_bits,
            fraction_bits,
            bias: (1 << (exponent_bits - 1)) - 1,
            encoding: Encoding::Ieee,
        }
    }

    /// IEEE binary16.
    pub fn float16() -> Dtype {
        Dtype::ieee(5, 10)
    }

    /// bfloat16.
    pub fn bfloat16() -> Dtype {
        Dtype::ieee(8, 7)
    }

    /// IEEE binary32.
    pub fn float32() -> Dtype {
        Dtype::ieee(8, 23)
    }

    /// IEEE binary64.
    pub fn float64() -> Dtype {
        Dtype::ieee(11, 52)
    }

    /// The width of a word of this type.
    pub fn bits(&self) -> u32 {
        match self {
            Dtype::Binary { exponent_bits, fraction_bits, .. } => 1 + exponent_bits + fraction_bits,
            Dtype::Integer { width, .. } => *width,
            Dtype::Bool => 1,
        }
    }

    /// The JSON Lean writes for the type (`DType.toJson`).
    pub fn to_json(&self) -> Json {
        match self {
            Dtype::Binary { exponent_bits, fraction_bits, bias, encoding } => Json::object([
                ("kind", Json::str("binary")),
                ("exponent_bits", Json::nat(*exponent_bits)),
                ("fraction_bits", Json::nat(*fraction_bits)),
                ("bias", Json::nat(*bias)),
                ("encoding", Json::str(match encoding {
                    Encoding::Ieee => "ieee",
                    Encoding::FiniteMaxNaN => "finiteMaxNaN",
                    Encoding::FiniteUnsignedZero => "finiteUnsignedZero",
                    Encoding::Finite => "finite",
                })),
            ]),
            Dtype::Integer { signed, width } => Json::object([
                ("kind", Json::str("integer")),
                ("signed", Json::Bool(*signed)),
                ("width", Json::nat(*width)),
            ]),
            Dtype::Bool => Json::str("bool"),
        }
    }

    /// The port of a tensor of this type and `shape`, with the scalar of the step that has it.
    fn port(&self, shape: &[u64]) -> (Json, Json) {
        match self {
            Dtype::Binary { .. } => (Json::object([("value", Json::nats(shape))]), self.to_json()),
            Dtype::Integer { signed, width } => (
                Json::object([(
                    "integer",
                    Json::object([
                        ("signed", Json::Bool(*signed)),
                        ("width", Json::nat(*width)),
                        ("shape", Json::nats(shape)),
                    ]),
                )]),
                Json::Null,
            ),
            Dtype::Bool => (Json::object([("bool", Json::nats(shape))]), Json::Null),
        }
    }
}

/// A Rust number with an element type, by its interchange word: the bits of a float, the two's
/// complement bits of an integer, `0` or `1` for a Boolean.
pub trait Element: Copy {
    /// The element type.
    fn dtype() -> Dtype;
    /// The word.
    fn word(self) -> u128;
}

impl Element for f32 {
    fn dtype() -> Dtype {
        Dtype::float32()
    }
    fn word(self) -> u128 {
        self.to_bits().into()
    }
}

impl Element for f64 {
    fn dtype() -> Dtype {
        Dtype::float64()
    }
    fn word(self) -> u128 {
        self.to_bits().into()
    }
}

impl Element for bool {
    fn dtype() -> Dtype {
        Dtype::Bool
    }
    fn word(self) -> u128 {
        self.into()
    }
}

macro_rules! integers {
    ($($t:ty, $u:ty, $signed:expr);*) => {$(
        impl Element for $t {
            fn dtype() -> Dtype {
                Dtype::Integer { signed: $signed, width: <$t>::BITS }
            }
            fn word(self) -> u128 {
                (self as $u).into()
            }
        }
    )*};
}

integers!(i8, u8, true; i16, u16, true; i32, u32, true; i64, u64, true; i128, u128, true;
    u8, u8, false; u16, u16, false; u32, u32, false; u64, u64, false; u128, u128, false);

/// A tensor: its element type, its shape and the word of each entry, in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    /// The element type.
    pub dtype: Dtype,
    /// The shape.
    pub shape: Vec<u64>,
    /// The words of the entries.
    pub words: Vec<u128>,
}

impl Tensor {
    /// The tensor of `shape` with the entries `values`, in row-major order. It panics when the
    /// number of entries is not the size of the shape.
    pub fn new<T: Element>(shape: &[u64], values: &[T]) -> Tensor {
        Tensor::from_words(T::dtype(), shape, values.iter().map(|v| v.word()).collect())
            .expect("the entries match the shape")
    }

    /// The tensor of `dtype` and `shape` with the words `words`, for any element type, such as a
    /// format Rust has no type for. A word must fit the type, and there is one per entry.
    pub fn from_words(dtype: Dtype, shape: &[u64], words: Vec<u128>) -> Result<Tensor, Error> {
        let size: u64 = shape.iter().product();
        if words.len() as u64 != size {
            return error(format!("{} words for a tensor of shape {shape:?}", words.len()));
        }
        let bits = dtype.bits();
        if bits < 128 && words.iter().any(|&w| w >> bits != 0) {
            return error(format!("a word wider than {bits} bits"));
        }
        Ok(Tensor { dtype, shape: shape.to_vec(), words })
    }

    /// The JSON of the tensor that Lean reads (`TorchLean.IR.loadValue`).
    pub fn to_json(&self) -> Json {
        Json::object([
            ("dtype", self.dtype.to_json()),
            ("shape", Json::nats(&self.shape)),
            ("bits", Json::Array(self.words.iter().map(|&w| Json::nat(w)).collect())),
        ])
    }
}

/// The element type of an operator field (`element`): the program's scalar, a Boolean or an
/// integer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElementKind {
    /// The scalar of the program.
    Scalar,
    /// A Boolean.
    Bool,
    /// An integer of `width` bits.
    Integer {
        /// Whether it is signed.
        signed: bool,
        /// Its width.
        width: u32,
    },
}

/// A reduction order (`TorchLean.Tensor.ReduceOrder`): the order in which a sum or a product
/// combines its entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Order {
    /// From the start value through the entries in index order.
    LeftFold,
    /// The balanced tree over the start value and the entries.
    Pairwise,
    /// The halving tree.
    Halving,
    /// The start value, then one partial per block of `width` consecutive entries.
    Blocked(u64),
    /// Blocks of `width` entries, each combined by the first order, then the block results by
    /// the second from the start value.
    Split(u64, Box<Order>, Box<Order>),
    /// `lanes` lanes of strided entries, each combined by the first order, then the lane results
    /// by the second from the start value.
    Stride(u64, Box<Order>, Box<Order>),
    /// The entries of the order from the last.
    Reverse(Box<Order>),
    /// A grid of blocks of `width` lanes, at most `blocks` blocks a pass: each lane adds its
    /// strided entries to the start value, each block halves its lanes, and the passes repeat
    /// over the block results.
    Grid(u64, u64),
}

impl Order {
    /// The JSON Lean reads (`TorchLean.Json.reduceOrder`).
    pub fn to_json(&self) -> Json {
        match self {
            Order::LeftFold => Json::str("leftFold"),
            Order::Pairwise => Json::str("pairwise"),
            Order::Halving => Json::str("halving"),
            Order::Blocked(width) => Json::object([("blocked", Json::nat(*width))]),
            Order::Split(width, inner, outer) => Json::Array(vec![
                Json::str("split"), Json::nat(*width), inner.to_json(), outer.to_json()]),
            Order::Stride(lanes, inner, outer) => Json::Array(vec![
                Json::str("stride"), Json::nat(*lanes), inner.to_json(), outer.to_json()]),
            Order::Reverse(order) => Json::Array(vec![Json::str("reverse"), order.to_json()]),
            Order::Grid(width, blocks) => Json::Array(vec![
                Json::str("grid"), Json::nat(*width), Json::nat(*blocks)]),
        }
    }
}

/// A field of an operator record (`Op.Wire.Field`), by kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Field {
    /// A shape.
    Shape(Vec<u64>),
    /// A list of shapes.
    Shapes(Vec<Vec<u64>>),
    /// A natural.
    Nat(u64),
    /// A list of naturals.
    Nats(Vec<u64>),
    /// A list of pairs of naturals.
    Pairs(Vec<(u64, u64)>),
    /// A Boolean.
    Bool(bool),
    /// A name.
    Name(String),
    /// An element type.
    Element(ElementKind),
    /// A reduction order.
    Order(Order),
}

impl Field {
    /// The kind of the field, as the op schema names it.
    pub fn kind(&self) -> &'static str {
        match self {
            Field::Shape(_) => "shape",
            Field::Shapes(_) => "shapes",
            Field::Nat(_) => "nat",
            Field::Nats(_) => "nats",
            Field::Pairs(_) => "pairs",
            Field::Bool(_) => "bool",
            Field::Name(_) => "name",
            Field::Element(_) => "element",
            Field::Order(_) => "order",
        }
    }

    /// The JSON of the field (`TorchLean.Json.ofOpField`): one member, named by its kind.
    pub fn to_json(&self) -> Json {
        let value = match self {
            Field::Shape(shape) | Field::Nats(shape) => Json::nats(shape),
            Field::Shapes(shapes) => Json::Array(shapes.iter().map(|s| Json::nats(s)).collect()),
            Field::Nat(n) => Json::nat(*n),
            Field::Pairs(pairs) => {
                Json::Array(pairs.iter().map(|&(i, j)| Json::nats(&[i, j])).collect())
            }
            Field::Bool(b) => Json::Bool(*b),
            Field::Name(name) => Json::str(name),
            Field::Element(ElementKind::Scalar) => Json::str("scalar"),
            Field::Element(ElementKind::Bool) => Json::str("bool"),
            Field::Element(ElementKind::Integer { signed, width }) => Json::object([(
                "integer",
                Json::object([("signed", Json::Bool(*signed)), ("width", Json::nat(*width))]),
            )]),
            Field::Order(order) => order.to_json(),
        };
        Json::Object(vec![(self.kind().to_owned(), value)])
    }
}

/// An operator's codec record, as Lean decodes it (`Op.decode`).
#[derive(Clone, Debug, PartialEq)]
pub struct Record(pub Json);

/// One binder of an operator in the op schema.
#[derive(Clone, Debug, PartialEq)]
struct Binder {
    name: String,
    /// The kind of its field, or `None` where the value decides it.
    kind: Option<String>,
    default: Option<Json>,
    optional: bool,
}

/// Lean's op schema (`TorchLean.IR.opSchema`): for each operator, its binders in record order with
/// their kinds and defaults, and the version of the records.
#[derive(Clone, Debug, PartialEq)]
pub struct Schema {
    version: Json,
    ops: Vec<(String, Vec<Binder>)>,
}

impl Schema {
    /// The schema from the JSON `torchlean_check --op-schema` writes.
    pub fn parse(text: &str) -> Result<Schema, Error> {
        let json = Json::parse(text).map_err(Error)?;
        if json.get("format").and_then(Json::as_str) != Some("torchlean.ir") {
            return error("op schema: not of format torchlean.ir");
        }
        let version = json.get("version").cloned().ok_or(Error("op schema: no version".into()))?;
        let mut ops = Vec::new();
        for op in json.get("ops").and_then(Json::as_array).ok_or(Error("op schema: no ops".into()))? {
            let tag = op.get("tag").and_then(Json::as_str).ok_or(Error("op schema: a tag".into()))?;
            let mut binders = Vec::new();
            for field in op.get("fields").and_then(Json::as_array).unwrap_or(&[]) {
                binders.push(Binder {
                    name: field.get("binder").and_then(Json::as_str).unwrap_or("").to_owned(),
                    kind: field.get("kind").and_then(Json::as_str).map(str::to_owned),
                    default: field.get("default").filter(|d| **d != Json::Null).cloned(),
                    optional: field.get("optional").and_then(Json::as_bool).unwrap_or(false),
                });
            }
            ops.push((tag.to_owned(), binders));
        }
        Ok(Schema { version, ops })
    }

    /// The record of the operator `tag` with the binders `binders`, given by name: one field per
    /// binder of the schema, in its order. A binder with a default may be left out; an optional one
    /// left out is not written unless a later binder is. A field must have the binder's kind; a
    /// binder whose value decides its kind takes any field. An unknown tag or binder, a missing one
    /// and a field of another kind are errors.
    pub fn record(&self, tag: &str, binders: &[(&str, Field)]) -> Result<Record, Error> {
        let Some((_, schema)) = self.ops.iter().find(|(t, _)| t == tag) else {
            return error(format!("op schema: no operator `{tag}`"));
        };
        for (name, _) in binders {
            if !schema.iter().any(|b| b.name == *name) {
                return error(format!("`{tag}` has no binder `{name}`"));
            }
        }
        let given = |b: &Binder| binders.iter().find(|(n, _)| *n == b.name).map(|(_, f)| f);
        let last = schema.iter().rposition(|b| given(b).is_some() || !b.optional);
        let mut fields = Vec::new();
        for binder in &schema[..last.map_or(0, |i| i + 1)] {
            fields.push(match given(binder) {
                Some(field) => {
                    if let Some(kind) = &binder.kind {
                        if kind != field.kind() {
                            return error(format!("`{tag}`: `{}` is a {kind}, not a {}",
                                binder.name, field.kind()));
                        }
                    }
                    field.to_json()
                }
                None => match &binder.default {
                    Some(default) => default.clone(),
                    None => return error(format!("`{tag}` needs the binder `{}`", binder.name)),
                },
            });
        }
        Ok(Record(Json::object([
            ("version", self.version.clone()),
            ("tag", Json::str(tag)),
            ("fields", Json::Array(fields)),
        ])))
    }
}

/// A step output, `[step, output]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ref {
    /// The step.
    pub step: usize,
    /// The output of the step.
    pub output: usize,
}

impl Ref {
    /// Output `output` of the same step.
    pub fn at(self, output: usize) -> Ref {
        Ref { output, ..self }
    }

    fn to_json(self) -> Json {
        Json::nats(&[self.step as u64, self.output as u64])
    }
}

/// A program under construction: its steps, the element type of each, the words of its constants
/// and the outputs it returns (`TorchLean.IR.Artifact`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Program {
    nodes: Vec<Json>,
    scalars: Vec<Json>,
    constants: Vec<Json>,
    outputs: Vec<Ref>,
}

impl Program {
    /// The program with no steps.
    pub fn new() -> Program {
        Program::default()
    }

    fn push(&mut self, node: Json, scalar: Json, constant: Json) -> Ref {
        self.nodes.push(node);
        self.scalars.push(scalar);
        self.constants.push(constant);
        Ref { step: self.nodes.len() - 1, output: 0 }
    }

    /// Argument `index` of the program, a tensor of `dtype` and `shape`.
    pub fn input(&mut self, index: usize, dtype: &Dtype, shape: &[u64]) -> Ref {
        let (port, scalar) = dtype.port(shape);
        let node = Json::object([(
            "input",
            Json::object([("index", Json::nat(index as u64)), ("port", port)]),
        )]);
        self.push(node, scalar, Json::Null)
    }

    /// A constant of the program.
    pub fn constant(&mut self, tensor: &Tensor) -> Ref {
        let (port, scalar) = tensor.dtype.port(&tensor.shape);
        let words = Json::Array(tensor.words.iter().map(|&w| Json::nat(w)).collect());
        self.push(Json::object([("const", port)]), scalar, words)
    }

    /// The operator `record` on the step outputs `inputs`, whose value outputs have the element type
    /// `dtype`: `None` for an operator with no value output.
    pub fn op(&mut self, record: &Record, inputs: &[Ref], dtype: Option<&Dtype>) -> Ref {
        let node = Json::object([(
            "op",
            Json::object([
                ("record", record.0.clone()),
                ("inputs", Json::Array(inputs.iter().map(|r| r.to_json()).collect())),
            ]),
        )]);
        self.push(node, dtype.map_or(Json::Null, Dtype::to_json), Json::Null)
    }

    /// Return `output` from the program, after the outputs returned so far.
    pub fn output(&mut self, output: Ref) {
        self.outputs.push(output);
    }

    /// The JSON of the artifact (`format` `torchlean.ir`).
    pub fn to_json(&self) -> Json {
        Json::object([
            ("format", Json::str("torchlean.ir")),
            ("nodes", Json::Array(self.nodes.clone())),
            ("scalars", Json::Array(self.scalars.clone())),
            ("constants", Json::Array(self.constants.clone())),
            ("outputs", Json::Array(self.outputs.iter().map(|r| r.to_json()).collect())),
        ])
    }
}

/// A run: the program, the arguments it ran on and the outputs it produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Capture {
    /// The program.
    pub program: Program,
    /// The arguments, in the order of the program's inputs.
    pub arguments: Vec<Tensor>,
    /// The outputs the run produced, in the order of the program's outputs.
    pub outputs: Vec<Tensor>,
}

impl Capture {
    /// The capture document.
    pub fn to_json(&self) -> Json {
        let tensors = |ts: &[Tensor]| Json::Array(ts.iter().map(Tensor::to_json).collect());
        Json::object([
            ("artifact", self.program.to_json()),
            ("arguments", tensors(&self.arguments)),
            ("reference_outputs", tensors(&self.outputs)),
        ])
    }

    /// Write the capture document to `path`.
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_json().to_string())
    }
}

/// The finding of one check of a report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    /// The check: `types`, `execute`, `compare` or `certify`.
    pub name: String,
    /// Its status: `checked`, `executed`, `compared` or `certified` when it passed.
    pub status: String,
    /// What the checker found.
    pub message: String,
}

/// The status of the finding of each check when that check passed.
const PASSED: [(&str, &str); 4] =
    [("types", "checked"), ("execute", "executed"), ("compare", "compared"), ("certify", "certified")];

impl Finding {
    /// Whether the check passed: its status is the passing one of its name.
    pub fn passed(&self) -> bool {
        PASSED.contains(&(self.name.as_str(), self.status.as_str()))
    }
}

/// The checker's report on a capture document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// Whether every check passed.
    pub ok: bool,
    /// The findings, one per check requested, in order.
    pub findings: Vec<Finding>,
}

impl Report {
    /// The report `report` on the checks `requests`.
    fn of_json(report: &Json, requests: &[&str]) -> Result<Report, Error> {
        if report.get("format").and_then(Json::as_str) != Some("torchlean.verification") {
            return error("the checker's report has another format");
        }
        let ok = report.get("ok").and_then(Json::as_bool).ok_or(Error("a report without ok".into()))?;
        let mut findings = Vec::new();
        for check in report.get("checks").and_then(Json::as_array).unwrap_or(&[]) {
            let text = |key| check.get(key).and_then(Json::as_str).map(str::to_owned)
                .ok_or(Error(format!("the checker's report has a finding without a {key}")));
            findings.push(Finding { name: text("name")?, status: text("status")?, message: text("message")? });
        }
        if findings.iter().map(|f| f.name.as_str()).ne(requests.iter().copied()) {
            return error("the checker's report does not cover the requested checks");
        }
        let known = |s: &str| s == "failed" || s == "unsupported" || PASSED.iter().any(|p| p.1 == s);
        if let Some(f) = findings.iter().find(|f| !known(&f.status)) {
            return error(format!("the checker's report has the unknown status `{}`", f.status));
        }
        if ok != findings.iter().all(Finding::passed) {
            return error("the checker's verdict conflicts with the statuses of its checks");
        }
        Ok(Report { ok, findings })
    }
}

/// TorchLean's checker executable, `torchlean_check` (or `verify` with the argument `ir`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checker {
    command: Vec<String>,
}

impl Checker {
    /// The checker at `executable`.
    pub fn new(executable: impl Into<PathBuf>) -> Checker {
        Checker { command: vec![executable.into().to_string_lossy().into_owned()] }
    }

    /// The checker run by a command, such as `["verify", "ir"]`.
    pub fn with_command(command: Vec<String>) -> Checker {
        Checker { command }
    }

    fn run(&self, arguments: &[&str]) -> Result<std::process::Output, Error> {
        let (program, prefix) = self.command.split_first().ok_or(Error("no checker".into()))?;
        Command::new(program)
            .args(prefix)
            .args(arguments)
            .output()
            .map_err(|e| Error(format!("cannot run the checker `{program}`: {e}")))
    }

    /// Lean's op schema, from `--op-schema`.
    pub fn schema(&self) -> Result<Schema, Error> {
        let path = std::env::temp_dir().join(format!("torchlean-schema-{}.json", std::process::id()));
        let path_text = path.to_string_lossy().into_owned();
        let output = self.run(&["--op-schema", &path_text])?;
        let text = std::fs::read_to_string(&path);
        let _ = std::fs::remove_file(&path);
        if !output.status.success() {
            return error(format!("the checker failed to write its op schema: {}",
                String::from_utf8_lossy(&output.stderr).trim()));
        }
        Schema::parse(&text.map_err(|e| Error(format!("op schema: {e}")))?)
    }

    /// Check the capture document at `path` with the `requests` (`types`, `execute`, `compare`,
    /// `certify`), and return the checker's report. The report must name the requested checks in
    /// order and give each a known status and a message, its verdict must be that every check
    /// passed, and the checker must exit with status 0 exactly then.
    pub fn check(&self, path: &Path, requests: &[&str]) -> Result<Report, Error> {
        let path_text = path.to_string_lossy().into_owned();
        let mut arguments = vec![path_text.as_str()];
        arguments.extend_from_slice(requests);
        let output = self.run(&arguments)?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let report = Json::parse(stdout.trim()).map_err(|e| {
            Error(format!("the checker wrote no report ({e}): {}",
                String::from_utf8_lossy(&output.stderr).trim()))
        })?;
        let report = Report::of_json(&report, requests)?;
        if report.ok != output.status.success() {
            return error("the checker's verdict conflicts with its exit status");
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCHEMA: &str = r#"{"format":"torchlean.ir","version":21,"ops":[
      {"tag":"relu","fields":[{"binder":"s","kind":"shape","default":null,"optional":false}]},
      {"tag":"reduce","fields":[{"binder":"s","kind":"shape","default":null,"optional":false},
        {"binder":"order","kind":"order","default":{"order":"leftFold"},"optional":false}]},
      {"tag":"attend","fields":[{"binder":"s","kind":"shape","default":null,"optional":false},
        {"binder":"weighting","kind":"bool","default":{"bool":true},"optional":true}]}]}"#;

    #[test]
    fn records_follow_the_schema() {
        let schema = Schema::parse(SCHEMA).unwrap();
        let relu = schema.record("relu", &[("s", Field::Shape(vec![2, 3]))]).unwrap();
        assert_eq!(relu.0.to_string(), r#"{"version":21,"tag":"relu","fields":[{"shape":[2,3]}]}"#);
        let reduce = schema.record("reduce", &[("s", Field::Shape(vec![4]))]).unwrap();
        assert!(reduce.0.to_string().ends_with(r#"[{"shape":[4]},{"order":"leftFold"}]}"#));
        let attend = schema.record("attend", &[("s", Field::Shape(vec![1]))]).unwrap();
        assert!(attend.0.to_string().ends_with(r#""fields":[{"shape":[1]}]}"#));
        assert!(schema.record("relu", &[("s", Field::Nat(2))]).is_err());
        assert!(schema.record("relu", &[]).is_err());
        assert!(schema.record("relu", &[("t", Field::Shape(vec![]))]).is_err());
        assert!(schema.record("exp", &[]).is_err());
    }

    #[test]
    fn words_are_the_bits_of_the_entries() {
        let t = Tensor::new(&[3], &[1.0f32, -0.0, f32::INFINITY]);
        assert_eq!(t.words, vec![0x3F80_0000, 0x8000_0000, 0x7F80_0000]);
        assert_eq!(Tensor::new(&[2], &[-1i8, 3]).words, vec![0xFF, 3]);
        assert!(Tensor::from_words(Dtype::float16(), &[1], vec![1 << 16]).is_err());
        assert!(Tensor::from_words(Dtype::float16(), &[2], vec![0]).is_err());
    }

    #[test]
    fn a_verdict_agrees_with_its_checks() {
        let read = |ok: bool, checks: &str| Report::of_json(&Json::parse(&format!(
            r#"{{"format":"torchlean.verification","ok":{ok},"checks":[{checks}]}}"#)).unwrap(),
            &["certify"]);
        assert!(read(true, r#"{"name":"certify","status":"certified","message":""}"#).unwrap().ok);
        assert!(!read(false, r#"{"name":"certify","status":"failed","message":"m"}"#).unwrap().ok);
        assert!(read(true, r#"{"name":"certify","status":"failed","message":"m"}"#).is_err());
        assert!(read(false, r#"{"name":"certify","status":"certified","message":""}"#).is_err());
        assert!(read(false, r#"{"name":"certify","status":"checked"}"#).is_err());
        assert!(read(false, r#"{"name":"certify","status":"fine","message":""}"#).is_err());
        assert!(read(true, r#"{"name":"types","status":"checked","message":""}"#).is_err());
        assert!(read(true, "").is_err());
    }
}
