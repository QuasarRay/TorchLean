//! A run checked from Rust: a two-layer network computed in Rust at binary32, written as a capture
//! document and checked by TorchLean's checker with `certify`.
//!
//! ```text
//! cargo run -- <torchlean_check> <capture.json>
//! ```
//!
//! The network is `y = relu(W₁ x + b₁) W₂ + b₂` on one input of eight entries. The first layer is
//! TorchLean's `linear`, which sums each row from `+0` in increasing order and adds the bias last.
//! The second is a `matmul` that sums in two lanes of strided entries and then adds the lanes, the
//! order of a kernel with two accumulators, which the program states as its own order. Two hidden
//! units carry a bias of `2²⁴` that the second layer cancels, so the order matters there: summed left
//! to right, the small products vanish into the large ones, and in two lanes they do not. The Rust
//! code computes exactly the stated sums, with one rounding per product and per addition, so the
//! outputs are the ones the program allows and `certify` passes. A run that changes any output word,
//! or a program that states another order for these sums, fails.

use std::path::Path;
use std::process::ExitCode;
use torchlean_check::{Capture, Checker, Dtype, Field, Order, Program, Schema, Tensor};

/// Deterministic values in `[-1, 1)`, from a linear congruential generator.
fn values(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// `relu` as TorchLean defines it: `0` at zero, else `max x 0`.
fn relu(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v.max(0.0)
    }
}

/// `W x + b` for `W` of shape `[rows, cols]`, each row summed from `+0` in increasing order.
fn linear(w: &[f32], b: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|i| (0..cols).fold(0.0f32, |s, k| s + w[i * cols + k] * x[k]) + b[i])
        .collect()
}

/// `a B` for a row `a` of `n` entries and `B` of shape `[n, p]`: each entry sums its products in
/// `lanes` lanes of strided entries, each lane from its first product, then the lanes from `+0`.
fn matmul_lanes(a: &[f32], b: &[f32], n: usize, p: usize, lanes: usize) -> Vec<f32> {
    (0..p)
        .map(|j| {
            let mut lane = vec![None::<f32>; lanes];
            for k in 0..n {
                let t = a[k] * b[k * p + j];
                lane[k % lanes] = Some(lane[k % lanes].map_or(t, |s| s + t));
            }
            lane.into_iter().flatten().fold(0.0f32, |s, v| s + v)
        })
        .collect()
}

/// The capture of the run: the program in TorchLean's operators, from the op schema, with the
/// weights as constants, the input as its argument and the outputs Rust computed.
fn capture(schema: &Schema) -> Result<Capture, Box<dyn std::error::Error>> {
    let (n, h, o, lanes) = (8, 4, 2, 2);
    let x = values(1, n);
    let w1 = values(2, h * n);
    // Hidden units 0 and 2 carry 2²⁴, which column 0 of the second layer cancels; units 1 and 3
    // carry 16, which keeps them positive, since each row of `W₁ x` lies within ±8.
    let large = (1u32 << 24) as f32;
    let b1 = vec![large, 16.0, large, 16.0];
    let mut w2 = values(4, h * o);
    (w2[0], w2[2 * o]) = (1.0, -1.0);
    let b2 = values(5, o);
    let hidden: Vec<f32> = linear(&w1, &b1, &x, h, n).into_iter().map(relu).collect();
    let y: Vec<f32> = matmul_lanes(&hidden, &w2, h, o, lanes)
        .into_iter()
        .zip(&b2)
        .map(|(v, b)| v + b)
        .collect();

    let float32 = Dtype::float32();
    let (n64, h64, o64) = (n as u64, h as u64, o as u64);
    let mut program = Program::new();
    let input = program.input(0, &float32, &[1, n64]);
    let w1 = program.constant(&Tensor::new(&[h64, n64], &w1));
    let b1 = program.constant(&Tensor::new(&[h64], &b1));
    let w2 = program.constant(&Tensor::new(&[h64, o64], &w2));
    let b2 = program.constant(&Tensor::new(&[1, o64], &b2));
    let linear = schema.record("linear", &[
        ("lead", Field::Shape(vec![1])),
        ("inDim", Field::Nat(n64)),
        ("outDim", Field::Nat(h64)),
    ])?;
    let first = program.op(&linear, &[w1, b1, input], Some(&float32));
    let relu = schema.record("relu", &[("s", Field::Shape(vec![1, h64]))])?;
    let first = program.op(&relu, &[first], Some(&float32));
    let lanes = Order::Stride(lanes as u64, Box::new(Order::LeftFold), Box::new(Order::LeftFold));
    let matmul = schema.record("matmul", &[
        ("batchA", Field::Shape(vec![])),
        ("batchB", Field::Shape(vec![])),
        ("batch", Field::Shape(vec![])),
        ("m", Field::Nat(1)),
        ("n", Field::Nat(h64)),
        ("p", Field::Nat(o64)),
        ("lv", Field::Bool(false)),
        ("rv", Field::Bool(false)),
        ("order", Field::Order(lanes)),
    ])?;
    let second = program.op(&matmul, &[first, w2], Some(&float32));
    let add = schema.record("add", &[("s", Field::Shape(vec![1, o64]))])?;
    let output = program.op(&add, &[second, b2], Some(&float32));
    program.output(output);
    Ok(Capture {
        program,
        arguments: vec![Tensor::new(&[1, n64], &x)],
        outputs: vec![Tensor::new(&[1, o64], &y)],
    })
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, checker, path] = arguments.as_slice() else {
        eprintln!("usage: torchlean-check <torchlean_check> <capture.json>");
        return ExitCode::from(2);
    };
    let checker = Checker::new(checker);
    let run = || -> Result<bool, Box<dyn std::error::Error>> {
        let capture = capture(&checker.schema()?)?;
        capture.write(Path::new(path))?;
        let report = checker.check(Path::new(path), &["types", "certify"])?;
        for finding in &report.findings {
            println!("{}: {} ({})", finding.name, finding.status, finding.message);
        }
        Ok(report.ok)
    };
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("torchlean-check: {e}");
            ExitCode::from(2)
        }
    }
}
