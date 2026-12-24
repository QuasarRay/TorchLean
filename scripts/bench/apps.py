#!/usr/bin/env python3
"""Time TorchLean's tensors on scientific and numerical programs against the frameworks people use.

  apps.py run TORCHLEAN OUT --phase cpu|gpu [--workloads w,...] [--sizes s,...]
              [--frameworks f,...] [--python F=PATH ...] [--cores 0-7] [--threads 8] [--reps 5]
              [--warmup 3] [--budget 30] [--timeout 300]
  apps.py report OUT [--md FILE]
  apps.py worker FRAMEWORK cpu|cuda WORKLOAD SIZES OUTDIR [--reps N] [--warmup N] [--budget S]

`run --phase cpu` runs every case of TORCHLEAN's `bench_apps` on the CPU, on Lean's loops and, with
a build that links LibTorch, on LibTorch's kernels (`--device libtorch`, and as `torchlean1` on one
CPU thread), and `run --phase gpu` runs it on CUDA, eager (`--no-replay`) and replayed (`--replay`,
the default). Each phase then runs the same program in the other frameworks of its device:

* `torch`: PyTorch, eager (and `torch1` on one CPU thread); `torch-compile`: under `torch.compile`;
* `jax`: JAX, the whole program under `jax.jit`;
* `tensorflow`: TensorFlow, the whole program under `tf.function(jit_compile=True)`, so XLA;
* `numpy`: NumPy, with SciPy's FFT, Cholesky solve and image filter (CPU);
* `cupy`: the same program in CuPy (CUDA);
* `networkx`: `networkx.pagerank` on the same graph (CPU, `pagerank` only, in binary64, the one
  precision that it has).

`--python jax=PATH` runs a framework in another Python environment than this script's. Run the GPU
phase on an idle GPU that `CUDA_VISIBLE_DEVICES` picks, with `NVIDIA_TF32_OVERRIDE=0`, which turns
TF32 off in every framework. Every CPU run is pinned with `taskset` to `--cores`, and the thread
pools of PyTorch, NumPy, SciPy, TensorFlow and Lean (`LEAN_NUM_THREADS`, on which TorchLean's CPU
tensors compute large folds in tasks, `Tensor.ofFlatFnTasks`) have `--threads` threads; JAX's has
one for each core of `--cores`.

A program runs at its sizes in one process per framework, and TorchLean's in one per size. The inputs
are on the device before the clock starts, then there are `--warmup` untimed runs, in which the
compilers compile, and up to `--reps` timed runs, each until the device is done, the median of which
is the result; the runs stop early once `--budget` seconds of timed runs have passed, and a process
is stopped after `--timeout` seconds for each of its sizes. A process starts only while the box is at
most `--max-busy` percent busy (default 50) and has 400 GB available, and the waits go to the log; at
100 it starts at once. A size of TorchLean is skipped when the time per
run of the size below it, scaled by the ratio of their work (`work`), exceeds `--timeout / 2`; the
record says so. The programs and their sizes are those of `TorchLeanExamples/Bench/Apps`: every
framework reads the same inputs, the SplitMix64 stream of
`TorchLeanExamples/Bench/Step/Synthetic.lean`, at binary32, and each case writes its outputs to
`OUT/outputs`. Monte Carlo draws its own random numbers in each framework, so its estimate is
checked against pi instead.

`report` prints one row per workload and size with the median times of every framework and the
result of comparing every output with PyTorch's on the same device (largest absolute difference
over the largest absolute PyTorch entry, against the workload's tolerance), then the box's busy
percent over each series.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = ["heat", "nbody", "gemm", "bmm", "solve", "scan", "sort", "pagerank", "blur",
             "montecarlo", "fft"]
SIZES = {
    "heat": [[256], [1024], [2048], [8192]],
    "nbody": [[256], [1024], [4096], [16384]],
    "gemm": [[256], [1024], [4096], [16384]],
    "bmm": [[256, 32], [64, 128], [16, 512], [64, 2048]],
    "solve": [[64], [256], [1024], [8192]],
    "scan": [[10**5], [10**6], [10**7], [10**8]],
    "sort": [[10**5], [10**6], [10**7], [10**8]],
    "pagerank": [[10**4], [10**5], [10**6], [10**7]],
    "blur": [[256], [1024], [2048], [8192]],
    "montecarlo": [[10**5], [10**6], [10**7], [10**9]],
    "fft": [[256, 256], [64, 4096], [16, 65536], [64, 1048576]],
}
ORDER = ["small", "medium", "large", "huge"]
SIZES = {w: dict(zip(ORDER, sizes)) for w, sizes in SIZES.items()}


def work(workload, ps):
    """The work of a case in arbitrary units, for scaling a time to the next size: the entries of a
    grid, pair table or vector, the multiply-adds of a product or factorization, `n log n` for a
    sort, and `b n^2` for the transform, which TorchLean's CPU tensors compute as a dense
    product."""
    import math
    if workload in ("gemm", "solve"):
        return ps[0] ** 3
    if workload == "bmm":
        return ps[0] * ps[1] ** 3
    if workload == "sort":
        return ps[0] * math.log2(ps[0])
    if workload == "fft":
        return ps[0] * ps[1] ** 2
    if workload in ("heat", "nbody", "blur"):
        return ps[0] ** 2
    return ps[0]
# Largest |a - b| over the largest |reference| that counts as agreement, per workload.
TOLERANCE = {"heat": 1e-5, "nbody": 1e-3, "gemm": 1e-4, "bmm": 1e-4, "solve": 1e-4, "scan": 1e-3,
             "sort": 0.0, "pagerank": 1e-4, "blur": 1e-5, "fft": 1e-3}
WHAT = {
    "heat": "10 explicit steps of the 2-D heat equation, n x n grid",
    "nbody": "one all-pairs N-body step, N bodies",
    "gemm": "matrix product, n x n",
    "bmm": "batched matrix product, b x n x n",
    "solve": "Cholesky solve of (K + n I) x = b, n x n",
    "scan": "sum and cumulative sum, n entries",
    "sort": "stable sort and top-64, n entries",
    "pagerank": "5 PageRank iterations, n nodes, 8n edges",
    "blur": "5 x 5 Gaussian, 3 channels, n x n (depthwise conv)",
    "montecarlo": "mean of 4/(1+u^2), n uniform draws",
    "fft": "real FFT, b signals of length n",
}


# ---- inputs: Synthetic.uniform of TorchLeanExamples/Bench/Step/Synthetic.lean ----

def draws(np, stream, count):
    """The top 24 bits of entries 0..count-1 of SplitMix64 stream `stream` (wrapping uint64)."""
    with np.errstate(over="ignore"):
        z = np.arange(count, dtype=np.uint64) + np.uint64(stream) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z >> np.uint64(40)


def uniform(np, shape, stream, lo=0.0, width=1.0):
    """`uniformOf shape stream lo width`: lo + width * u in binary64, rounded once to binary32."""
    count = 1
    for d in shape:
        count *= d
    u = draws(np, stream, count).astype(np.float64) / 16777216.0
    return (lo + width * u).astype(np.float32).reshape(shape)


def gaussian(np, c, k):
    """`gaussian c k` of Main.lean, in its order of operations."""
    r = float(k // 2)
    g = [float(np.exp(-((i - r) ** 2) / 2)) for i in range(k)]
    total = 0.0
    for v in reversed(g):  # List.sum is a right fold from 0
        total = v + total
    total = total ** 2
    w = np.array([[g[a] * g[b] / total for b in range(k)] for a in range(k)], dtype=np.float64)
    return np.broadcast_to(w.astype(np.float32), (c, 1, k, k)).copy()


def graph(np, n):
    """`graphOf n`: edges i -> i + 1 and i -> draw(10, 7 i + j) mod n for j < 7, in order."""
    src = np.repeat(np.arange(n, dtype=np.int64), 8)
    rnd = (draws(np, 10, 7 * n).astype(np.int64) % n).reshape(n, 7)
    dst = np.concatenate([((np.arange(n) + 1) % n)[:, None], rnd], axis=1).reshape(-1)
    return src, dst


def inputs(np, workload, ps):
    """The inputs of a case as NumPy binary32 arrays (and integer edge lists)."""
    if workload == "heat":
        return {"u": uniform(np, [ps[0], ps[0]], 0)}
    if workload == "nbody":
        n = ps[0]
        mass = ((0.5 + draws(np, 3, n).astype(np.float64) / 16777216.0) / n).astype(np.float32)
        return {"x": uniform(np, [n, 3], 1, -1.0, 2.0), "v": np.zeros((n, 3), np.float32),
                "mass": mass}
    if workload == "gemm":
        n = ps[0]
        return {"a": uniform(np, [n, n], 4, -0.5), "b": uniform(np, [n, n], 5, -0.5)}
    if workload == "bmm":
        b, n = ps
        return {"a": uniform(np, [b, n, n], 4, -0.5), "b": uniform(np, [b, n, n], 5, -0.5)}
    if workload == "solve":
        n = ps[0]
        u = draws(np, 6, n * n).astype(np.float64).reshape(n, n) / 16777216.0
        k = ((u + u.T) / 2 - 0.5).astype(np.float32)
        return {"k": k, "b": uniform(np, [n], 7), "gamma": np.float32(n)}
    if workload == "scan":
        return {"x": uniform(np, [ps[0]], 8)}
    if workload == "sort":
        return {"x": uniform(np, [ps[0]], 9)}
    if workload == "pagerank":
        n = ps[0]
        src, dst = graph(np, n)
        degree = np.bincount(src, minlength=n).astype(np.float64)
        return {"src": src, "dst": dst, "inverse": (1.0 / degree).astype(np.float32),
                "rank": np.full(n, np.float32(1.0 / n), np.float32),
                "teleport": np.float32(0.15 / n), "n": n}
    if workload == "blur":
        return {"image": uniform(np, [3, ps[0], ps[0]], 11), "kernel": gaussian(np, 3, 5)}
    if workload == "montecarlo":
        return {"n": ps[0]}
    if workload == "fft":
        return {"x": uniform(np, ps, 12, -0.5)}
    raise ValueError(workload)


# ---- the programs in PyTorch and NumPy ----

def torch_program(torch, workload, xs, device):
    """The program of a case in PyTorch on `device`, as a function of no arguments returning its
    outputs, with the inputs on the device."""
    F = torch.nn.functional
    t = {k: torch.from_numpy(v).to(device) if hasattr(v, "shape") and v.shape != () else v
         for k, v in xs.items()}
    if workload == "heat":
        def heat():
            u = t["u"]
            n = u.shape[0]

            def zr():
                return torch.zeros(1, n, device=device)

            def zc():
                return torch.zeros(n, 1, device=device)
            # Each shift fills its own zero row or column, as `shiftRows` and `shiftColumns` do.
            for _ in range(10):
                nb = ((torch.cat([zr(), u[:-1]], 0) + torch.cat([u[1:], zr()], 0))
                      + (torch.cat([zc(), u[:, :-1]], 1) + torch.cat([u[:, 1:], zc()], 1)))
                u = u + (nb - u * 4) * 0.2
            return [u]
        return heat
    if workload == "nbody":
        def nbody():
            x, v, m = t["x"], t["v"], t["mass"]
            d = x[None, :, :] - x[:, None, :]
            r2 = (d * d).sum(2)
            inv = 1 / torch.sqrt(r2 + 0.01)
            w = (inv * inv) * inv * m[None, :]
            a = (d * w[:, :, None]).sum(1)
            v = v + a * 0.01
            x = x + v * 0.01
            return [x, v]
        return nbody
    if workload == "gemm":
        return lambda: [t["a"] @ t["b"]]
    if workload == "bmm":
        return lambda: [torch.bmm(t["a"], t["b"])]
    if workload == "solve":
        def solve():
            a = t["k"] + float(xs["gamma"]) * torch.eye(t["k"].shape[0], device=device)
            low = torch.linalg.cholesky(a)
            return [torch.cholesky_solve(t["b"][:, None], low)[:, 0]]
        return solve
    if workload == "scan":
        return lambda: [t["x"].sum(), torch.cumsum(t["x"], 0)]
    if workload == "sort":
        return lambda: [torch.sort(t["x"], stable=True).values, torch.topk(t["x"], 64).values]
    if workload == "pagerank":
        src, dst = t["src"], t["dst"]
        n = xs["n"]

        def pagerank():
            r = t["rank"]
            for _ in range(5):
                share = r * t["inverse"]
                incoming = torch.zeros(n, device=device).index_add_(0, dst, share[src])
                r = incoming * 0.85 + float(xs["teleport"])
            return [r]
        return pagerank
    if workload == "blur":
        return lambda: [F.conv2d(t["image"], t["kernel"], padding=2, groups=3)]
    if workload == "montecarlo":
        n = xs["n"]

        def montecarlo():
            u = torch.rand(n, device=device)
            return [((1 / (u * u + 1)) * 4).mean()]
        return montecarlo
    if workload == "fft":
        return lambda: [torch.view_as_real(torch.fft.rfft(t["x"]))]
    raise ValueError(workload)


def array_program(np, workload, xs, threads):
    """The program of a case in NumPy and SciPy, or, with `cupy` as `np`, in CuPy."""
    gpu = np.__name__ == "cupy"
    if gpu:
        from cupyx.scipy import linalg, ndimage
        xs = {k: np.asarray(v) if getattr(v, "shape", ()) != () else v for k, v in xs.items()}
    else:
        from scipy import fft as transforms, linalg, ndimage
    if workload == "heat":
        def heat():
            u = xs["u"]
            n = u.shape[0]

            def zr():
                return np.zeros((1, n), np.float32)

            def zc():
                return np.zeros((n, 1), np.float32)
            for _ in range(10):
                nb = ((np.concatenate([zr(), u[:-1]], 0) + np.concatenate([u[1:], zr()], 0))
                      + (np.concatenate([zc(), u[:, :-1]], 1)
                         + np.concatenate([u[:, 1:], zc()], 1)))
                u = u + (nb - u * np.float32(4)) * np.float32(0.2)
            return [u]
        return heat
    if workload == "nbody":
        def nbody():
            x, v, m = xs["x"], xs["v"], xs["mass"]
            d = x[None, :, :] - x[:, None, :]
            r2 = (d * d).sum(2)
            inv = np.float32(1) / np.sqrt(r2 + np.float32(0.01))
            w = (inv * inv) * inv * m[None, :]
            a = (d * w[:, :, None]).sum(1)
            v = v + a * np.float32(0.01)
            x = x + v * np.float32(0.01)
            return [x, v]
        return nbody
    if workload in ("gemm", "bmm"):
        return lambda: [np.matmul(xs["a"], xs["b"])]
    if workload == "solve":
        def solve():
            a = xs["k"] + xs["gamma"] * np.eye(xs["k"].shape[0], dtype=np.float32)
            if gpu:
                low = np.linalg.cholesky(a)
                y = linalg.solve_triangular(low, xs["b"], lower=True)
                return [linalg.solve_triangular(low, y, lower=True, trans="T")]
            return [linalg.cho_solve(linalg.cho_factor(a, lower=True), xs["b"])]
        return solve
    if workload == "scan":
        return lambda: [xs["x"].sum(dtype=np.float32), np.cumsum(xs["x"])]
    if workload == "sort":
        def sort():
            x = xs["x"]
            top = np.partition(x, x.size - 64)[x.size - 64:]
            return [np.sort(x, kind="stable"), np.sort(top)[::-1]]
        return sort
    if workload == "pagerank":
        src, dst, n = xs["src"], xs["dst"], xs["n"]

        def pagerank():
            r = xs["rank"]
            for _ in range(5):
                share = r * xs["inverse"]
                incoming = np.bincount(dst, weights=share[src], minlength=n).astype(np.float32)
                r = incoming * np.float32(0.85) + xs["teleport"]
            return [r]
        return pagerank
    if workload == "blur":
        # One kernel for every channel, and it is symmetric, so a correlation is the convolution.
        kernel = xs["kernel"][:1, 0]
        return lambda: [ndimage.correlate(xs["image"], kernel, mode="constant")]
    if workload == "montecarlo":
        rng = np.random.default_rng(0)

        def montecarlo():
            u = rng.random(xs["n"], dtype=np.float32)
            return [((np.float32(1) / (u * u + np.float32(1))) * np.float32(4)).mean()]
        return montecarlo
    if workload == "fft":
        rfft = np.fft.rfft if gpu else lambda x: transforms.rfft(x, workers=threads)

        def fft():
            y = rfft(xs["x"])
            return [y.view(np.float32).reshape(*y.shape, 2)]
        return fft
    raise ValueError(workload)


def jax_program(jax, workload, xs):
    """The program of a case in JAX, one function under `jax.jit` from the inputs, which are on the
    default device, to the outputs."""
    np, lax = jax.numpy, jax.lax
    n = xs.get("n")
    arrays = {k: jax.device_put(v) for k, v in xs.items() if k != "n"}
    if workload == "montecarlo":
        arrays = {"key": jax.random.key(0)}

    def heat(u):
        rows, cols = np.zeros((1, u.shape[1]), u.dtype), np.zeros((u.shape[0], 1), u.dtype)
        for _ in range(10):
            nb = ((np.concatenate([rows, u[:-1]], 0) + np.concatenate([u[1:], rows], 0))
                  + (np.concatenate([cols, u[:, :-1]], 1) + np.concatenate([u[:, 1:], cols], 1)))
            u = u + (nb - u * 4) * 0.2
        return [u]

    def nbody(x, v, mass):
        d = x[None, :, :] - x[:, None, :]
        inv = 1 / np.sqrt((d * d).sum(2) + 0.01)
        w = (inv * inv) * inv * mass[None, :]
        v = v + (d * w[:, :, None]).sum(1) * 0.01
        return [x + v * 0.01, v]

    def solve(k, b, gamma):
        low = np.linalg.cholesky(k + gamma * np.eye(k.shape[0], dtype=k.dtype))
        return [jax.scipy.linalg.cho_solve((low, True), b)]

    def pagerank(src, dst, inverse, rank, teleport):
        for _ in range(5):
            share = rank * inverse
            rank = np.zeros(n, rank.dtype).at[dst].add(share[src]) * 0.85 + teleport
        return [rank]

    def blur(image, kernel):
        return [lax.conv_general_dilated(image[None], kernel, (1, 1), ((2, 2), (2, 2)),
                                         feature_group_count=3)[0]]

    def montecarlo(key):
        u = jax.random.uniform(key, (n,), np.float32)
        return [((1 / (u * u + 1)) * 4).mean()]

    def fft(x):
        y = np.fft.rfft(x)
        return [np.stack([y.real, y.imag], -1)]
    program = jax.jit({
        "heat": heat, "nbody": nbody, "solve": solve, "pagerank": pagerank, "blur": blur,
        "montecarlo": montecarlo, "fft": fft,
        "gemm": lambda a, b: [a @ b], "bmm": lambda a, b: [a @ b],
        "scan": lambda x: [x.sum(), np.cumsum(x)],
        "sort": lambda x: [np.sort(x, stable=True), lax.top_k(x, 64)[0]]}[workload])
    return lambda: jax.block_until_ready(program(**arrays))


def tensorflow_program(tf, workload, xs):
    """The program of a case in TensorFlow, one function compiled by XLA. The images of `blur` have
    their channels last, the layout of TensorFlow's convolutions on every device."""
    n = xs.get("n")
    if workload == "blur":
        xs = {"image": xs["image"].transpose(1, 2, 0)[None],
              "kernel": xs["kernel"].transpose(2, 3, 0, 1)}
    arrays = {k: tf.constant(v) for k, v in xs.items() if k != "n"}

    def heat(u):
        rows, cols = tf.zeros((1, u.shape[1])), tf.zeros((u.shape[0], 1))
        for _ in range(10):
            nb = ((tf.concat([rows, u[:-1]], 0) + tf.concat([u[1:], rows], 0))
                  + (tf.concat([cols, u[:, :-1]], 1) + tf.concat([u[:, 1:], cols], 1)))
            u = u + (nb - u * 4) * 0.2
        return [u]

    def nbody(x, v, mass):
        d = x[None, :, :] - x[:, None, :]
        inv = 1 / tf.sqrt(tf.reduce_sum(d * d, 2) + 0.01)
        w = (inv * inv) * inv * mass[None, :]
        v = v + tf.reduce_sum(d * w[:, :, None], 1) * 0.01
        return [x + v * 0.01, v]

    def solve(k, b, gamma):
        low = tf.linalg.cholesky(k + gamma * tf.eye(k.shape[0]))
        return [tf.linalg.cholesky_solve(low, b[:, None])[:, 0]]

    def pagerank(src, dst, inverse, rank, teleport):
        for _ in range(5):
            share = rank * inverse
            rank = tf.math.unsorted_segment_sum(tf.gather(share, src), dst, n) * 0.85 + teleport
        return [rank]

    def montecarlo():
        u = tf.random.uniform((n,))
        return [tf.reduce_mean((1 / (u * u + 1)) * 4)]

    def fft(x):
        y = tf.signal.rfft(x)
        return [tf.stack([tf.math.real(y), tf.math.imag(y)], -1)]
    program = tf.function({
        "heat": heat, "nbody": nbody, "solve": solve, "pagerank": pagerank,
        "montecarlo": montecarlo, "fft": fft,
        "gemm": lambda a, b: [a @ b], "bmm": lambda a, b: [a @ b],
        "blur": lambda image, kernel: [tf.transpose(
            tf.nn.depthwise_conv2d(image, kernel, [1, 1, 1, 1], "SAME")[0], (2, 0, 1))],
        "scan": lambda x: [tf.reduce_sum(x), tf.cumsum(x)],
        "sort": lambda x: [tf.sort(x), tf.math.top_k(x, 64).values]}[workload], jit_compile=True)

    def run():
        ys = program(**arrays)
        tf.test.experimental.sync_devices()
        return ys
    return run


def networkx_program(np, networkx, xs):
    """`networkx.pagerank` with five iterations. It stops where the change of the ranks is below
    `n * tol`, so `tol` is put between the changes of the fourth and the fifth."""
    src, dst, n = xs["src"], xs["dst"], xs["n"]
    ranks = [np.full(n, 1 / n)]
    for _ in range(5):
        share = ranks[-1][src] / 8
        ranks.append(np.bincount(dst, weights=share, minlength=n) * 0.85 + 0.15 / n)
    fourth, fifth = (np.abs(ranks[k] - ranks[k - 1]).sum() for k in (4, 5))
    graph = networkx.MultiDiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(zip(src.tolist(), dst.tolist()))
    tol = (fourth * fifth) ** 0.5 / n
    return lambda: [networkx.pagerank(graph, alpha=0.85, max_iter=5, tol=tol)]


def backend(a, np):
    """(build, sync, host, version) of a framework: `build(xs)` is the program of the case with the
    inputs on the device, `sync()` waits for the device, and `host(y)` is an output as an array."""
    gpu, sync, host = a.device == "cuda", lambda: None, np.asarray
    if a.framework in ("torch", "torch1", "torch-compile"):
        import torch
        torch.set_num_threads(1 if a.framework == "torch1" else a.threads)
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        compiled = torch.compile if a.framework == "torch-compile" else lambda program: program
        return (lambda xs: compiled(torch_program(torch, a.workload, xs, a.device)),
                torch.cuda.synchronize if gpu else sync, lambda y: y.detach().cpu().numpy(),
                torch.__version__)
    if a.framework == "jax":
        import jax
        jax.config.update("jax_default_matmul_precision", "highest")
        assert (jax.default_backend() == "gpu") == gpu, jax.default_backend()
        return lambda xs: jax_program(jax, a.workload, xs), sync, host, jax.__version__
    if a.framework == "tensorflow":
        import tensorflow
        tensorflow.config.experimental.enable_tensor_float_32_execution(False)
        assert bool(tensorflow.config.list_physical_devices("GPU")) == gpu
        tensorflow.config.threading.set_intra_op_parallelism_threads(a.threads)
        return (lambda xs: tensorflow_program(tensorflow, a.workload, xs), sync, host,
                tensorflow.__version__)
    if a.framework == "cupy":
        import cupy
        return (lambda xs: array_program(cupy, a.workload, xs, a.threads),
                cupy.cuda.get_current_stream().synchronize, cupy.asnumpy, cupy.__version__)
    if a.framework == "networkx":
        import networkx
        return (lambda xs: networkx_program(np, networkx, xs), sync,
                lambda y: np.array([y[k] for k in range(len(y))]), networkx.__version__)
    import scipy
    return (lambda xs: array_program(np, a.workload, xs, a.threads), sync, host,
            f"{np.__version__}, SciPy {scipy.__version__}")


def worker(a):
    """The sizes of one program in a framework, each with a record on its own line: build the
    inputs, warm up, time, write the outputs."""
    import numpy as np
    build, sync, host, version = backend(a, np)
    os.makedirs(a.outdir, exist_ok=True)
    for size in a.sizes.split(","):
        record = {"workload": a.workload, "size": size, "device": a.device,
                  "framework": a.framework, "version": version}
        try:
            record.update(measure(a, build(inputs(np, a.workload, SIZES[a.workload][size])), sync))
            label = f"{a.workload}-{size}-{a.device}-{a.framework}"
            ys, record["outputs"] = record.pop("ys"), []
            for k, y in enumerate(ys):
                path = os.path.join(a.outdir, f"{label}-{k}.f32")
                np.ascontiguousarray(host(y), dtype=np.float32).tofile(path)
                record["outputs"].append(path)
            del ys, y
        except Exception as e:  # out of memory, or an input that the framework refuses
            record = dict(record, error=f"{type(e).__name__}: {e}"[:300])
            record.pop("ys", None)
        print(json.dumps(record), flush=True)


def measure(a, program, sync):
    """The times of the warm-up and of the timed runs, and the outputs of one more run."""
    warm, timed = [], []
    for i in range(a.warmup + a.reps):
        start = time.perf_counter_ns()
        ys = program()
        sync()
        (warm if i < a.warmup else timed).append(time.perf_counter_ns() - start)
        del ys
        if sum(timed) > a.budget * 1e9:
            break
    return {"warmup_ns": warm, "times_ns": timed, "ys": program()}


# ---- the runs ----

# The frameworks beside TorchLean, each with its devices.
FRAMEWORKS = {"torch": ("cpu", "cuda"), "torch1": ("cpu",), "torch-compile": ("cpu", "cuda"),
              "jax": ("cpu", "cuda"), "tensorflow": ("cpu", "cuda"), "numpy": ("cpu",),
              "cupy": ("cuda",), "networkx": ("cpu",)}


def busy_sample():
    """(busy jiffies, total jiffies) of /proc/stat's cpu line."""
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]
    return sum(v) - idle, sum(v)


def busy_since(s0):
    b0, t0 = s0
    b1, t1 = busy_sample()
    return round(100.0 * (b1 - b0) / max(1, t1 - t0), 1)


def gate(max_busy, log):
    """Wait while the box is more than `max_busy` percent busy over 5 s or has under 400 GB
    available, logging each wait; at 100 percent, return at once."""
    if max_busy >= 100:
        return None
    while True:
        s0 = busy_sample()
        time.sleep(5)
        busy = busy_since(s0)
        with open("/proc/meminfo") as f:
            avail = next(int(ln.split()[1]) for ln in f if ln.startswith("MemAvailable")) >> 20
        if busy <= max_busy and avail >= 400:
            return busy
        log.write(f"{time.strftime('%H:%M:%SZ', time.gmtime())} waiting: busy {busy}%, "
                  f"{avail} GB available\n")
        log.flush()
        time.sleep(25)


def run_cases(cmd, env, timeout, log, max_busy=50, written=None):
    """Run one process, once the box is quiet enough (`gate`): the records that it prints, one on a
    line, or writes to the file `written`, and, if it fails, a record of the failure at the end."""
    gate(max_busy, log)
    start = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        lines = (e.stdout or b"").decode().splitlines()
        return [json.loads(ln) for ln in lines if ln.startswith("{") and ln.endswith("}")] + [
            {"error": f"timeout after {timeout} s", "wall_s": round(time.time() - start, 1)}]
    log.write(f"$ {' '.join(cmd)}\n{p.stdout}{p.stderr}\n")
    log.flush()
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if written and p.returncode == 0:
        with open(written) as f:
            lines = [f.read()]
    records = [json.loads(ln) for ln in lines]
    if p.returncode != 0 or not lines:
        records.append({"error": f"exit {p.returncode}: {p.stderr.strip()[-300:]}"})
    records[-1]["wall_s"] = round(time.time() - start, 1)
    return records


def portable(cmd, names):
    """The command line without this machine's paths: those of `names` renamed, programs by their
    own name."""
    return " ".join(names.get(c) or (os.path.basename(c) if os.path.isabs(c) else c) for c in cmd)


def hardware(phase):
    """The name of the processor or of the GPU that a phase measures."""
    if phase == "gpu":
        import torch
        return torch.cuda.get_device_name()
    with open("/proc/cpuinfo") as f:
        name = next(ln.split(":", 1)[1] for ln in f if ln.startswith("model name"))
    return re.sub(r"\((R|TM)\)| CPU| @.*", "", name).strip()


def run(a):
    os.makedirs(a.out, exist_ok=True)
    outs = os.path.join(a.out, "outputs")
    workloads = a.workloads.split(",") if a.workloads else WORKLOADS
    sizes = a.sizes.split(",") if a.sizes else ORDER
    pools = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LEAN_NUM_THREADS"]
    env = dict(os.environ, **dict.fromkeys(pools, str(a.threads)))
    if a.phase == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    single = dict(env, **dict.fromkeys(pools, "1"))
    pin = ["taskset", "-c", a.cores] if a.phase == "cpu" else []
    common = ["--reps", str(a.reps), "--warmup", str(a.warmup), "--budget", str(a.budget)]
    device = "cuda" if a.phase == "gpu" else "cpu"
    sides = ([("torchlean", "cpu", False), ("torchlean", "libtorch", False),
              ("torchlean1", "libtorch", False)] if device == "cpu"
             else [("torchlean", "cuda", False), ("torchlean", "cuda", True)])
    sides += [(f, device, False) for f, devices in FRAMEWORKS.items() if device in devices]
    python = dict(p.split("=", 1) for p in a.python)
    if a.frameworks:
        keep = a.frameworks.split(",")
        sides = [sd for sd in sides if sd[0] + ("-replay" if sd[2] else "") in keep]
    machine = hardware(a.phase)
    results = os.path.join(a.out, f"results-{a.phase}.jsonl")
    with open(results, "a") as res, open(os.path.join(a.out, f"log-{a.phase}.txt"), "a") as log:
        for w in workloads:
            for framework, device, replay in sides:
                if framework == "networkx" and w != "pagerank":
                    continue
                s0 = busy_sample()

                def save(rec, size, cmd):
                    rec.update({"workload": w, "size": size, "device": device, "hardware": machine,
                                "command": portable(cmd, {outs: "OUT", os.path.abspath(__file__):
                                                             "scripts/bench/apps.py"}),
                                "framework": framework + ("-replay" if replay else ""),
                                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                    res.write(json.dumps(rec) + "\n")
                    res.flush()

                ours = framework.startswith("torchlean")
                if not ours:
                    cmd = pin + [python.get(framework, sys.executable), "-I",
                                 os.path.abspath(__file__), "worker", framework, device, w,
                                 ",".join(sizes), outs, "--threads", str(a.threads)] + common
                    recs = run_cases(cmd, env, a.timeout * len(sizes), log, a.max_busy)
                    for k, size in enumerate(sizes):
                        save(dict(recs[min(k, len(recs) - 1)]), size, cmd)
                slow = None
                for size in sizes if ours else ():
                    cmd = pin + [a.torchlean, "bench_apps", "--workload", w, "--size", size,
                                 "--device", device, "--out", outs] + common
                    if replay:
                        cmd.append("--replay")
                    elif device == "cuda":
                        cmd.append("--no-replay")
                    predicted = None
                    if slow is not None:
                        per, below = slow
                        predicted = per * work(w, SIZES[w][size]) / work(w, SIZES[w][below])
                    if predicted is not None and predicted > a.timeout / 2:
                        rec = {"skipped": f"predicted {predicted:.0f} s per run from the "
                               f"{slow[0]:.1f} s of size {slow[1]}"}
                    else:
                        rec = run_cases(cmd, single if framework == "torchlean1" else env,
                                        a.timeout, log, a.max_busy)[-1]
                        times = rec.get("times_ns") or []
                        if "error" in rec:
                            slow = (float(a.timeout), size)
                        elif times:
                            slow = (statistics.median(times) / 1e9, size)
                    save(rec, size, cmd)
                busy = busy_since(s0)
                res.write(json.dumps({"series": [w, framework + ("-replay" if replay else ""),
                                                  device], "busy": busy}) + "\n")
                res.flush()
                print(f"{w} {framework}{'-replay' if replay else ''} {device}: busy {busy}%",
                      flush=True)


# ---- the report ----

def load(out):
    recs, busy = {}, {}
    for phase in ("cpu", "gpu"):
        path = os.path.join(out, f"results-{phase}.jsonl")
        if not os.path.exists(path):
            continue
        for line in open(path):
            r = json.loads(line)
            if "series" in r:
                w, f, d = r["series"]
                busy[(w, f, d)] = r["busy"]
            else:
                recs[(r["workload"], r["size"], r["framework"], r["device"])] = r
    return recs, busy


def median_ms(r):
    if r is None:
        return None, "-"
    if "skipped" in r:
        return None, "skipped"
    if "error" in r:
        if "no admissible kernel capsule" in r["error"]:
            return None, "GAP"
        if "exit -15" in r["error"]:
            return None, "stopped"
        return None, "timeout" if "timeout" in r["error"] else "error"
    if r.get("note", "").startswith("gap"):
        return None, "GAP"
    t = r.get("times_ns") or []
    if not t:
        return None, "-"
    m = statistics.median(t) / 1e6
    n = len(t)
    text = f"{m / 1e3:.3g} s" if m >= 1000 else f"{m:.3g}"
    return m, text + ("" if n >= 5 else f" ({n})")


def compare(np, r, ref, workload):
    """(error, ok) of the outputs of `r` against those of `ref`."""
    if r is None or ref is None or "outputs" not in r or "outputs" not in ref:
        return None
    errs = []
    for pa, pb in zip(r["outputs"], ref["outputs"]):
        a, b = np.fromfile(pa, np.float32), np.fromfile(pb, np.float32)
        if a.shape != b.shape:
            return (float("inf"), False)
        scale = float(np.max(np.abs(b))) or 1.0
        errs.append(float(np.max(np.abs(a.astype(np.float64) - b))) / scale if a.size else 0.0)
    e = max(errs) if errs else 0.0
    return (e, e <= TOLERANCE.get(workload, 1e-4))


def pi_check(np, r):
    if r is None or "outputs" not in r:
        return None
    est = float(np.fromfile(r["outputs"][0], np.float32)[0])
    n = SIZES["montecarlo"][r["size"]][0]
    return (abs(est - np.pi) / (0.6416 / n ** 0.5), abs(est - np.pi) <= 6 * 0.6416 / n ** 0.5)


def report(a):
    import numpy as np
    recs, busy = load(a.out)
    cols = [("TL CPU", "torchlean", "cpu"), ("TL LibTorch CPU", "torchlean", "libtorch"),
            ("TL LibTorch CPU 1 thread", "torchlean1", "libtorch"),
            ("TL CUDA", "torchlean", "cuda"),
            ("TL CUDA replay", "torchlean-replay", "cuda"), ("PT CPU", "torch", "cpu"),
            ("PT CPU 1 thread", "torch1", "cpu"), ("PT CUDA", "torch", "cuda")]
    cols += [(f"{f} {'CUDA' if d == 'cuda' else 'CPU'}", f, d) for f, devices in FRAMEWORKS.items()
             if not f.startswith("torch") or f == "torch-compile" for d in devices]
    lines = ["| workload | size | " + " | ".join(c[0] for c in cols) +
             " | TL/PT CPU | TL LibTorch/PT CPU | TL/PT CPU 1 thread | TL/PT CUDA eager |"
             " TL/PT CUDA replay | outputs vs PT |",
             "|---|---|" + "---|" * (len(cols) + 6)]
    mismatches = []
    for w in WORKLOADS:
        for size in ORDER:
            row = {c[0]: median_ms(recs.get((w, size, c[1], c[2]))) for c in cols}
            if all(v[0] is None and v[1] == "-" for v in row.values()):
                continue

            def ratio(x, y):
                if x is None or not y:
                    return "-"
                return f"{x / y:,.0f}" if x / y >= 100 else f"{x / y:.3g}"
            checks, worst = [], 0.0
            for name, fw, dev in cols:
                r = recs.get((w, size, fw, dev))
                if w == "montecarlo":
                    c = pi_check(np, r)
                    if c is not None:
                        checks.append(f"{name.replace('TL CUDA replay', 'replay')} {c[0]:.1f}σ"
                                      + ("" if c[1] else " MISMATCH"))
                        if not c[1]:
                            mismatches.append((w, size, name, f"{c[0]:.1f} sigma from pi"))
                    continue
                if fw == "torch":
                    continue
                ref = recs.get((w, size, "torch", "cuda" if dev == "cuda" else "cpu"))
                c = compare(np, r, ref, w)
                if c is not None:
                    worst = max(worst, c[0])
                    if not c[1]:
                        checks.append(f"{name} {c[0]:.2g} MISMATCH")
                        mismatches.append((w, size, name, f"error {c[0]:.3g}"))
            dims = "x".join(str(p) for p in SIZES[w][size])
            if w != "montecarlo":
                checks.insert(0, f"max {worst:.1g} (tol {TOLERANCE[w]:g})")
            lines.append(f"| {w} | {size} ({dims}) | " + " | ".join(row[c[0]][1] for c in cols) +
                         f" | {ratio(row['TL CPU'][0], row['PT CPU'][0])} | "
                         f"{ratio(row['TL LibTorch CPU'][0], row['PT CPU'][0])} | "
                         f"{ratio(row['TL CPU'][0], row['PT CPU 1 thread'][0])} | "
                         f"{ratio(row['TL CUDA'][0], row['PT CUDA'][0])} | "
                         f"{ratio(row['TL CUDA replay'][0], row['PT CUDA'][0])} | "
                         f"{'; '.join(checks)} |")
    text = "\n".join(lines) + "\n"
    text += "\nBusy % per series (workload: " + ", ".join(f"{c[0]}" for c in cols) + "):\n\n"
    for w in WORKLOADS:
        vals = [busy.get((w, c[1], c[2])) for c in cols]
        if any(v is not None for v in vals):
            text += f"- {w}: " + ", ".join("-" if v is None else f"{v}" for v in vals) + "\n"
    if mismatches:
        text += "\nMismatches:\n\n" + "".join(f"- {w} {size}, {name}: {what}\n"
                                                for w, size, name, what in mismatches)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("torchlean")
    r.add_argument("out")
    r.add_argument("--phase", choices=["cpu", "gpu"], required=True)
    r.add_argument("--workloads")
    r.add_argument("--sizes")
    r.add_argument("--frameworks", help="a comma list of torchlean, torchlean1, torchlean-replay, "
                   + ", ".join(FRAMEWORKS) + " (default: those of the phase)")
    r.add_argument("--python", action="append", default=[], metavar="FRAMEWORK=PATH",
                   help="the Python that has the framework (default: this one)")
    r.add_argument("--cores", default="0-7")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--warmup", type=int, default=3)
    r.add_argument("--budget", type=int, default=30)
    r.add_argument("--timeout", type=int, default=300)
    r.add_argument("--max-busy", type=float, default=50,
                   help="start a case only while the box is at most this busy (percent)")
    rp = sub.add_parser("report")
    rp.add_argument("out")
    rp.add_argument("--md")
    wk = sub.add_parser("worker")
    wk.add_argument("framework", choices=list(FRAMEWORKS))
    wk.add_argument("device", choices=["cpu", "cuda"])
    wk.add_argument("workload", choices=WORKLOADS)
    wk.add_argument("sizes", help="a comma list of " + ", ".join(ORDER))
    wk.add_argument("outdir")
    wk.add_argument("--threads", type=int, default=8)
    wk.add_argument("--reps", type=int, default=5)
    wk.add_argument("--warmup", type=int, default=3)
    wk.add_argument("--budget", type=int, default=30)
    a = p.parse_args()
    {"run": run, "report": report, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
