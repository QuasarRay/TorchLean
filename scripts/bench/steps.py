#!/usr/bin/env python3
"""Time and peak GPU memory of one training step, in TorchLean, PyTorch and JAX.

  steps.py run TORCHLEAN OUT [--cases mlp,gpt2] [--frameworks torchlean,torch,torch-compile,jax]
               [--rounds 1] [--warmup 20] [--steps 100] [--python F=PATH ...] [--data-dir data]
  steps.py worker FRAMEWORK CASE

TORCHLEAN is the `torchlean` executable of a CUDA build. `run` times every case of `CASES` in every
framework, each run in its own process, and appends one record per run to OUT/results-steps.jsonl:
the time of every timed step, the peak of the framework's allocator, the first and the last loss,
the command and the version. `figures.py --import-steps` reads it.

The PyTorch and JAX models are those of `bench_wide`, `bench_step`, `bench_charcnn` and `bench_gat`
layer for layer, in binary32 without TF32, on one minibatch of the same shape that stays on the
GPU, with the same optimizer. PyTorch runs its own operators (`scaled_dot_product_attention`,
`nn.GRU`, the fused forms that `torch.optim` picks), JAX `jax.nn.dot_product_attention`, `lax.scan`
and optax under one `jax.jit` of the whole step, whose old state it may overwrite. TorchLean
replays its steps as CUDA graphs where the command has that option. A step is timed from a clock
reading before the call to one after the device has finished, after twenty steps of warm-up, which
include every compilation, and a run stops after a minute of timed steps. `bench_charcnn` and
`bench_gat` read the loss back in every step, so their twins do too. `bench_charcnn` also uploads a
new batch of character indices and makes it one-hot on the GPU in every step, which its twins don't.

The peak is the most memory the process had allocated by its last timed step:
`torch.cuda.max_memory_allocated`, `peak_bytes_in_use` in JAX, and `peakBytes` in TorchLean, which
reads the counter of LibTorch's allocator, the same one as PyTorch's. `bench_charcnn` and
`bench_gat` don't report it.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import apps  # noqa: E402

def wide(model, **sizes):
    return ["bench_wide", "--model", model, *(w for k, v in sizes.items() for w in (f"--{k}", str(v)))]


def step(arch, **sizes):
    return ["bench_step", "--arch", arch, *(w for k, v in sizes.items() for w in (f"--{k}", str(v)))]


def protocol(command, warmup, steps, out):
    """The options of TorchLean's command for `warmup` untimed steps and then `steps` timed ones,
    replayed. `bench_charcnn` and `bench_gat` have twenty steps of warm-up of their own."""
    if command in ("bench_wide", "bench_step"):
        return ["--warmup-steps", str(warmup), "--warmup-seconds", "3600", "--min-steps", str(steps),
                "--max-steps", str(steps), "--min-seconds", "0", "--max-seconds", "60", "--replay"]
    return ["--steps", str(20 + steps), "--metrics-out", out]


def transformer(**kw):
    """The options of the Transformer models, with the defaults of `bench_step`."""
    return dict(dict(kind="transformer", ff=4, qkv_bias=False, tied=False, opt=("sgd", 0.01, 0.0)), **kw)


def gpt(batch, seq, width, depth, heads):
    return (step("transformer", batch=batch, seq=seq, width=width, heads=heads, depth=depth,
                 vocab=256, lr=0.01),
            transformer(inputs="onehot", batch=batch, seq=seq, width=width, heads=heads,
                        depth=depth, classes=256))


def gpt2(batch, seq, heads, depth):
    return (wide("gpt2", batch=batch, seq=seq, heads=heads, depth=depth),
            transformer(inputs="tokens", batch=batch, seq=seq, width=64 * heads, heads=heads,
                        depth=depth, classes=50257, qkv_bias=True, tied=True,
                        opt=("adamw", 3e-4, 0.01)))


def vit(batch, image, patch, width, heads, depth, classes):
    return (step("vit", batch=batch, image=image, patch=patch, width=width, heads=heads,
                 depth=depth, classes=classes, lr=0.01),
            transformer(inputs="images", batch=batch, image=image, patch=patch, width=width,
                        heads=heads, depth=depth, classes=classes))


ADAM, MOMENTUM = ("adam", 1e-3, 0.0), ("sgd", 0.01, 0.9)

# Each case: TorchLean's command and the options of its twins.
CASES = {
    "mlp": (wide("mlp"), dict(kind="mlp", batch=128, opt=ADAM)),
    "lenet5": (wide("lenet5"), dict(kind="lenet5", batch=128, opt=MOMENTUM)),
    "cnn": (step("cnn", batch=64, image=32, channels="32,64,128", classes=10, lr=0.01),
            dict(kind="cnn", batch=64, opt=("sgd", 0.01, 0.0))),
    "resnet20": (wide("resnet20"), dict(kind="resnet20", batch=128, opt=("sgd", 0.1, 0.9))),
    "gru": (wide("gru"), dict(kind="gru", batch=32, opt=ADAM)),
    "encoder": (wide("encoder"),
                transformer(inputs="sequence", batch=32, seq=128, features=32, width=256, heads=4,
                            depth=4, classes=10, opt=ADAM)),
    "vit": vit(64, 32, 4, 128, 4, 2, 10),
    "gpt-small": gpt(8, 64, 128, 2, 4),
    "gpt-medium": gpt(8, 128, 256, 4, 4),
    "gcn": (["bench_wide", "--model", "gcn", "--data-dir", "DATA"],
            dict(kind="gcn", opt=("adam", 0.01, 0.0))),
    "gat": (["bench_gat", "--lr", "0.005", "--weight-decay", "0.0005", "--patience", "100",
             "--device", "cuda", "--data-dir", "DATA"],
            dict(kind="gat", opt=("adam", 0.005, 5e-4), read_loss=True)),
    "charcnn": (["bench_charcnn", "--batch-size", "128", "--lr", "0.01", "--halve-every-epochs",
                 "3", "--batch-order", "ORDER", "--device", "cuda", "--data-dir", "DATA"],
                dict(kind="charcnn", batch=128, opt=MOMENTUM, read_loss=True)),
    "resnet50": (wide("resnet50", batch=64),
                 dict(kind="resnet50", batch=64, opt=("sgd", 0.1, 0.9))),
    "resnet50-256": (wide("resnet50", batch=256),
                     dict(kind="resnet50", batch=256, opt=("sgd", 0.1, 0.9))),
    "vit-b16": vit(64, 224, 16, 768, 12, 12, 1000),
    "vit-b16-256": vit(256, 224, 16, 768, 12, 12, 1000),
    "gpt2": gpt2(8, 1024, 12, 12),
    "gpt2-32": gpt2(32, 1024, 12, 12),
    "gpt2-medium": gpt2(8, 1024, 16, 24),
    "gpt2-large": gpt2(8, 1024, 20, 36),
}


def tokens_of(o):
    """The length of the sequence that the Transformer blocks see."""
    return (o["image"] // o["patch"]) ** 2 if o["inputs"] == "images" else o["seq"]


# ---- the minibatch, as TorchLeanExamples/Bench/Step/Synthetic.lean draws it ----

def minibatch(np, o, data_dir):
    """(input, target, graph) as NumPy arrays."""
    kind, b = o["kind"], o.get("batch")
    count = lambda shape: math.prod(shape)

    def symmetric(*shape):
        return apps.uniform(np, shape, 1, -1.0, 2.0)

    def labels(classes, *shape):
        return (apps.draws(np, 2, count(shape)) % classes).astype(np.int64).reshape(shape)

    if kind in ("mlp", "lenet5"):
        return symmetric(b, 1, 28, 28), labels(10, b), None
    if kind in ("cnn", "resnet20"):
        return symmetric(b, 3, 32, 32), labels(10, b), None
    if kind == "resnet50":
        return symmetric(b, 3, 224, 224), labels(1000, b), None
    if kind == "gru":
        return symmetric(b, 32, 64), labels(16, b, 32), None
    if kind == "charcnn":
        x = np.eye(71, dtype=np.float32)[(apps.draws(np, 3, b * 1014) % 71).astype(np.int64)]
        return np.ascontiguousarray(x[:, 1:].reshape(b, 1014, 70).transpose(0, 2, 1)), labels(4, b), None
    if kind == "transformer":
        if o["inputs"] == "images":
            return symmetric(b, 3, o["image"], o["image"]), labels(o["classes"], b), None
        if o["inputs"] == "sequence":
            return symmetric(b, o["features"], o["seq"]), labels(o["classes"], b), None
        w = (apps.draws(np, 3, b * (o["seq"] + 1)) % o["classes"]).astype(np.int64)
        w = w.reshape(b, o["seq"] + 1)
        x = w[:, :-1] if o["inputs"] == "tokens" else np.eye(o["classes"], dtype=np.float32)[w[:, :-1]]
        return x, w[:, 1:], None
    cora = os.path.join(data_dir, "cora")
    x = np.load(os.path.join(cora, "cora_X.npy")).astype(np.float64)
    y = np.load(os.path.join(cora, "cora_y.npy")).astype(np.int64)
    e = np.load(os.path.join(cora, "cora_edges.npy")).astype(np.int64)
    total = x.sum(1, keepdims=True)
    x = (x / np.where(total == 0, 1, total)).astype(np.float32)
    e = e[e[:, 0] != e[:, 1]]
    loops = np.arange(x.shape[0])
    src, dst = np.concatenate([e[:, 0], loops]), np.concatenate([e[:, 1], loops])
    degree = np.bincount(dst).astype(np.float64)
    weight = (1 / np.sqrt(degree[src] * degree[dst])).astype(np.float32)
    return x, y[:140], (src, dst, weight)


# ---- PyTorch ----

def torch_model(torch, o, graph):
    from torch import nn
    import torch.nn.functional as F
    kind = o["kind"]

    class Block(nn.Module):
        """A pre-norm Transformer block, with separate query, key and value maps."""

        def __init__(self, d, heads, bias, causal):
            super().__init__()
            self.heads, self.causal = heads, causal
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.q, self.k, self.v = (nn.Linear(d, d, bias=bias) for _ in range(3))
            self.out, self.fc1, self.fc2 = nn.Linear(d, d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

        def forward(self, x):
            b, t, d = x.shape
            y = self.ln1(x)
            q, k, v = (m(y).view(b, t, self.heads, -1).transpose(1, 2)
                       for m in (self.q, self.k, self.v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
            x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            d, inputs = o["width"], o["inputs"]
            self.causal = inputs in ("onehot", "tokens")
            if inputs == "images":
                self.embed = nn.Conv2d(3, d, o["patch"], stride=o["patch"])
            elif inputs == "sequence":
                self.embed = nn.Conv1d(o["features"], d, 1)
            elif inputs == "tokens":
                self.embed = nn.Embedding(o["classes"], d)
                nn.init.normal_(self.embed.weight, std=0.02)
            else:
                self.embed = nn.Linear(o["classes"], d, bias=False)
            self.positions = nn.Parameter(0.02 * torch.randn(tokens_of(o), d))
            self.blocks = nn.ModuleList(Block(d, o["heads"], o["qkv_bias"], self.causal)
                                        for _ in range(o["depth"]))
            self.ln = nn.LayerNorm(d)
            if not o["tied"]:
                self.head = nn.Linear(d, o["classes"])

        def forward(self, x):
            x = self.embed(x)
            if not self.causal:
                x = x.flatten(2).transpose(1, 2)
            x = x + self.positions
            for block in self.blocks:
                x = block(x)
            x = self.ln(x)
            if o["tied"]:
                return F.linear(x, self.embed.weight)
            return self.head(x if self.causal else x.mean(1))

    def conv_bn(c, n, kernel, stride=1):
        return nn.Sequential(nn.Conv2d(c, n, kernel, stride=stride, padding=kernel // 2, bias=False),
                             nn.BatchNorm2d(n))

    class Residual(nn.Module):
        """A basic block with the zero-padding shortcut, or with `width` a bottleneck with a
        projection."""

        def __init__(self, c, n, stride, width=None):
            super().__init__()
            if width is None:
                self.branch = nn.Sequential(conv_bn(c, n, 3, stride), nn.ReLU(), conv_bn(n, n, 3))
                self.shortcut = nn.Identity()
            else:
                self.branch = nn.Sequential(conv_bn(c, width, 1), nn.ReLU(),
                                            conv_bn(width, width, 3, stride), nn.ReLU(),
                                            conv_bn(width, n, 1))
                self.shortcut = nn.Identity() if c == n else conv_bn(c, n, 1, stride)
            self.pad = width is None and c != n

        def forward(self, x):
            if self.pad:
                s = x[:, :, ::2, ::2]
                s = torch.cat([s, torch.zeros_like(s)], 1)
            else:
                s = self.shortcut(x)
            return torch.relu(self.branch(x) + s)

    class Recurrent(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru, self.head = nn.GRU(64, 128, batch_first=True), nn.Linear(128, 16)

        def forward(self, x):
            return self.head(self.gru(x)[0])

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.l2 = nn.Linear(1433, 16, bias=False), nn.Linear(16, 7, bias=False)
            self.b1, self.b2 = nn.Parameter(torch.zeros(16)), nn.Parameter(torch.zeros(7))

        def propagate(self, h):
            src, dst, w = graph
            return torch.zeros_like(h).index_add_(0, dst, h[src] * w[:, None])

        def forward(self, x):
            h = torch.relu(self.propagate(self.l1(x)) + self.b1)
            return (self.propagate(self.l2(h)) + self.b2)[:140]

    class Attention(nn.Module):
        """A graph attention layer over the edge list."""

        def __init__(self, c, width, heads):
            super().__init__()
            self.heads, self.width = heads, width
            self.lin = nn.Linear(c, heads * width, bias=False)
            self.source = nn.Parameter(0.1 * torch.randn(heads, width))
            self.target = nn.Parameter(0.1 * torch.randn(heads, width))
            self.bias = nn.Parameter(torch.zeros(heads * width))

        def forward(self, x):
            src, dst, _ = graph
            n = x.shape[0]
            h = self.lin(x).view(n, self.heads, self.width)
            e = F.leaky_relu((h * self.source).sum(-1)[src] + (h * self.target).sum(-1)[dst], 0.2)
            index = dst[:, None].expand_as(e)
            top = torch.zeros(n, self.heads, device=x.device).scatter_reduce(
                0, index, e.detach(), "amax", include_self=False)
            e = torch.exp(e - top[dst])
            total = torch.zeros_like(top).index_add(0, dst, e)
            a = F.dropout(e / total[dst], 0.6, self.training)
            out = torch.zeros_like(h).index_add(0, dst, h[src] * a[:, :, None])
            return out.reshape(n, -1) + self.bias

    if kind == "transformer":
        return Transformer()
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256),
                             nn.ReLU(), nn.Linear(256, 10))
    if kind == "lenet5":
        return nn.Sequential(nn.Conv2d(1, 6, 5, padding=2), nn.Tanh(), nn.AvgPool2d(2),
                             nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2), nn.Flatten(),
                             nn.Linear(400, 120), nn.Tanh(), nn.Linear(120, 84), nn.Tanh(),
                             nn.Linear(84, 10))
    if kind == "cnn":
        layers = []
        for c, n in ((3, 32), (32, 64), (64, 128)):
            layers += [nn.Conv2d(c, n, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        return nn.Sequential(*layers, nn.Flatten(), nn.Linear(2048, 10))
    if kind == "charcnn":
        layers = []
        for i, k in enumerate((7, 7, 3, 3, 3, 3)):
            layers += [nn.Conv1d(256 if i else 70, 256, k), nn.ReLU()]
            layers += [nn.MaxPool1d(3)] if i in (0, 1, 5) else []
        return nn.Sequential(*layers, nn.Flatten(), nn.Linear(8704, 1024), nn.ReLU(), nn.Dropout(0.5),
                             nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, 4))
    if kind == "gru":
        return Recurrent()
    if kind == "gcn":
        return GCN()
    if kind == "gat":
        head = lambda logits: logits[:140]

        class GAT(nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden, self.out = Attention(1433, 8, 8), Attention(64, 7, 1)

            def forward(self, x):
                x = F.elu(self.hidden(F.dropout(x, 0.6, self.training)))
                return head(self.out(F.dropout(x, 0.6, self.training)))
        return GAT()
    pool = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
    if kind == "resnet20":
        blocks = [Residual(c, n, s) for c, n, s in stages(kind)]
        return nn.Sequential(conv_bn(3, 16, 3), nn.ReLU(), *blocks, *pool, nn.Linear(64, 10))
    blocks = [Residual(c, n, s, n // 4) for c, n, s in stages(kind)]
    return nn.Sequential(conv_bn(3, 64, 7, 2), nn.ReLU(), nn.MaxPool2d(3, 2, 1), *blocks, *pool,
                         nn.Linear(2048, 1000))


def stages(kind):
    """(channels in, channels out, stride) of every residual block."""
    c, plan = ((16, ((16, 3), (32, 3), (64, 3))) if kind == "resnet20"
               else (64, ((256, 3), (512, 4), (1024, 6), (2048, 3))))
    out = []
    for i, (n, blocks) in enumerate(plan):
        for k in range(blocks):
            out.append((c, n, 2 if i and k == 0 else 1))
            c = n
    return out


def torch_step(o, compiled, data_dir):
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    x, y, graph = minibatch(np, o, data_dir)
    x, y = torch.from_numpy(np.ascontiguousarray(x)).cuda(), torch.from_numpy(np.ascontiguousarray(y)).cuda()
    graph = graph and [torch.from_numpy(g).cuda() for g in graph]
    model = torch_model(torch, o, graph).cuda()
    name, lr, extra = o["opt"]
    optimizer = (torch.optim.SGD(model.parameters(), lr=lr, momentum=extra) if name == "sgd" else
                 (torch.optim.Adam if name == "adam" else torch.optim.AdamW)(
                     model.parameters(), lr=lr, weight_decay=extra))

    def objective(x, y):
        out = model(x)
        return F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))

    objective = torch.compile(objective) if compiled else objective

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = objective(x, y)
        loss.backward()
        optimizer.step()
        return loss.detach()

    return (step, torch.cuda.synchronize, torch.cuda.max_memory_allocated,
            sum(p.numel() for p in model.parameters()), torch.__version__)


# ---- JAX ----

def jax_model(jax, o, graph):
    """(parameters, buffers, forward) with `forward(parameters, buffers, x, key)` giving the logits
    and the new buffers, the running statistics of batch normalization."""
    import numpy as np
    jnp, lax, nn = jax.numpy, jax.lax, jax.nn
    rng, kind = np.random.default_rng(0), o["kind"]

    def draw(bound, *shape):
        return rng.uniform(-bound, bound, shape).astype(np.float32)

    def dense(c, n, bias=True):
        p = {"w": draw(c ** -0.5, n, c)}
        return dict(p, b=draw(c ** -0.5, n)) if bias else p

    def filters(c, n, *kernel, bias=True):
        bound = (c * math.prod(kernel)) ** -0.5
        p = {"w": draw(bound, n, c, *kernel)}
        return dict(p, b=draw(bound, n)) if bias else p

    def linear(p, x):
        y = x @ p["w"].T
        return y + p["b"] if "b" in p else y

    def conv(p, x, stride=1, padding=0):
        d = x.ndim - 2
        names = ("NCHW", "OIHW", "NCHW") if d == 2 else ("NCH", "OIH", "NCH")
        y = lax.conv_general_dilated(x, p["w"], (stride,) * d, ((padding, padding),) * d,
                                     dimension_numbers=names)
        return y + p["b"].reshape(-1, *(1,) * d) if "b" in p else y

    def pool(x, k, stride=None, padding=0, mean=False):
        d = x.ndim - 2
        y = lax.reduce_window(x, 0.0 if mean else -jnp.inf, lax.add if mean else lax.max,
                              (1, 1) + (k,) * d, (1, 1) + (stride or k,) * d,
                              ((0, 0),) * 2 + ((padding, padding),) * d)
        return y / k ** d if mean else y

    def dropout(key, x, p):
        return jnp.where(jax.random.bernoulli(key, 1 - p, x.shape), x / (1 - p), 0.0)

    flat = lambda x: x.reshape(x.shape[0], -1)

    if kind == "mlp":
        ps = [dense(784, 256), dense(256, 256), dense(256, 10)]

        def forward(ps, bs, x, key):
            h = nn.relu(linear(ps[1], nn.relu(linear(ps[0], flat(x)))))
            return linear(ps[2], h), bs
        return ps, [], forward
    if kind == "lenet5":
        ps = [filters(1, 6, 5, 5), filters(6, 16, 5, 5), dense(400, 120), dense(120, 84), dense(84, 10)]

        def forward(ps, bs, x, key):
            x = pool(jnp.tanh(conv(ps[0], x, padding=2)), 2, mean=True)
            x = flat(pool(jnp.tanh(conv(ps[1], x)), 2, mean=True))
            return linear(ps[4], jnp.tanh(linear(ps[3], jnp.tanh(linear(ps[2], x))))), bs
        return ps, [], forward
    if kind == "cnn":
        ps = [filters(3, 32, 3, 3), filters(32, 64, 3, 3), filters(64, 128, 3, 3), dense(2048, 10)]

        def forward(ps, bs, x, key):
            for p in ps[:3]:
                x = pool(nn.relu(conv(p, x, padding=1)), 2)
            return linear(ps[3], flat(x)), bs
        return ps, [], forward
    if kind == "charcnn":
        ps = [filters(256 if i else 70, 256, k) for i, k in enumerate((7, 7, 3, 3, 3, 3))]
        ps += [dense(8704, 1024), dense(1024, 1024), dense(1024, 4)]

        def forward(ps, bs, x, key):
            for i, p in enumerate(ps[:6]):
                x = nn.relu(conv(p, x))
                x = pool(x, 3) if i in (0, 1, 5) else x
            k1, k2 = jax.random.split(key)
            x = dropout(k1, nn.relu(linear(ps[6], flat(x))), 0.5)
            return linear(ps[8], dropout(k2, nn.relu(linear(ps[7], x)), 0.5)), bs
        return ps, [], forward
    if kind == "gru":
        n = 128
        ps = {"x": dense(64, 3 * n), "h": dense(n, 3 * n), "head": dense(n, 16)}

        def forward(ps, bs, x, key):
            def cell(h, xt):
                hh = linear(ps["h"], h)
                r, z = nn.sigmoid(xt[:, :n] + hh[:, :n]), nn.sigmoid(xt[:, n:2 * n] + hh[:, n:2 * n])
                new = jnp.tanh(xt[:, 2 * n:] + r * hh[:, 2 * n:])
                h = (1 - z) * new + z * h
                return h, h
            xs = linear(ps["x"], x).transpose(1, 0, 2)
            _, hs = lax.scan(cell, jnp.zeros((x.shape[0], n), jnp.float32), xs)
            return linear(ps["head"], hs.transpose(1, 0, 2)), bs
        return ps, [], forward
    if kind == "gcn":
        src, dst, w = graph
        ps = [dense(1433, 16, False), np.zeros(16, np.float32), dense(16, 7, False),
              np.zeros(7, np.float32)]

        def forward(ps, bs, x, key):
            spread = lambda h: jax.ops.segment_sum(h[src] * w[:, None], dst, h.shape[0])
            h = nn.relu(spread(linear(ps[0], x)) + ps[1])
            return (spread(linear(ps[2], h)) + ps[3])[:140], bs
        return ps, [], forward
    if kind == "gat":
        src, dst, _ = graph
        layer = lambda c, width, heads: {
            "lin": dense(c, heads * width, False), "source": draw(0.1, heads, width),
            "target": draw(0.1, heads, width), "bias": np.zeros(heads * width, np.float32)}

        def attend(p, x, key):
            n = x.shape[0]
            h = linear(p["lin"], x).reshape(n, *p["source"].shape)
            e = nn.leaky_relu((h * p["source"]).sum(-1)[src] + (h * p["target"]).sum(-1)[dst], 0.2)
            top = lax.stop_gradient(jax.ops.segment_max(e, dst, n))
            e = jnp.exp(e - top[dst])
            a = dropout(key, e / jax.ops.segment_sum(e, dst, n)[dst], 0.6)
            return jax.ops.segment_sum(h[src] * a[:, :, None], dst, n).reshape(n, -1) + p["bias"]

        def forward(ps, bs, x, key):
            k = jax.random.split(key, 4)
            h = nn.elu(attend(ps[0], dropout(k[0], x, 0.6), k[1]))
            return attend(ps[1], dropout(k[2], h, 0.6), k[3])[:140], bs
        return [layer(1433, 8, 8), layer(64, 7, 1)], [], forward
    if kind == "transformer":
        d, heads, inputs = o["width"], o["heads"], o["inputs"]
        causal = inputs in ("onehot", "tokens")
        norm = lambda: {"g": np.ones(d, np.float32), "b": np.zeros(d, np.float32)}

        def layer_norm(p, x):
            mean = x.mean(-1, keepdims=True)
            var = ((x - mean) ** 2).mean(-1, keepdims=True)
            return (x - mean) / jnp.sqrt(var + 1e-5) * p["g"] + p["b"]

        ps = {"positions": draw(0.02, tokens_of(o), d), "ln": norm(),
              "blocks": [{"ln1": norm(), "q": dense(d, d, o["qkv_bias"]), "k": dense(d, d, o["qkv_bias"]),
                          "v": dense(d, d, o["qkv_bias"]), "out": dense(d, d), "ln2": norm(),
                          "fc1": dense(d, 4 * d), "fc2": dense(4 * d, d)} for _ in range(o["depth"])]}
        if causal:
            ps["embed"] = draw(0.02, o["classes"], d)
        else:
            ps["embed"] = (filters(3, d, o["patch"], o["patch"]) if inputs == "images"
                           else filters(o["features"], d, 1))
        if not o["tied"]:
            ps["head"] = dense(d, o["classes"])

        def forward(ps, bs, x, key):
            if inputs == "tokens":
                x = ps["embed"][x]
            elif inputs == "onehot":
                x = x @ ps["embed"]
            else:
                x = conv(ps["embed"], x, o.get("patch", 1))
                x = x.reshape(x.shape[0], d, -1).transpose(0, 2, 1)
            x = x + ps["positions"]
            for p in ps["blocks"]:
                y = layer_norm(p["ln1"], x)
                q, k, v = (linear(p[m], y).reshape(*x.shape[:2], heads, -1) for m in "qkv")
                y = nn.dot_product_attention(q, k, v, is_causal=causal)
                x = x + linear(p["out"], y.reshape(x.shape))
                x = x + linear(p["fc2"], nn.gelu(linear(p["fc1"], layer_norm(p["ln2"], x)), approximate=True))
            x = layer_norm(ps["ln"], x)
            if o["tied"]:
                return x @ ps["embed"].T, bs
            return linear(ps["head"], x if causal else x.mean(1)), bs
        return ps, [], forward

    # The residual networks: a convolution and its batch normalization are one entry of `ps` and
    # one of `bs`, in the order in which `forward` uses them.
    ps, bs = [], []

    def add(c, n, k):
        ps.append(dict(filters(c, n, k, k, bias=False), g=np.ones(n, np.float32), s=np.zeros(n, np.float32)))
        bs.append((np.zeros(n, np.float32), np.ones(n, np.float32)))

    bottleneck = kind == "resnet50"
    add(3, 64 if bottleneck else 16, 7 if bottleneck else 3)
    for c, n, s in stages(kind):
        w = n // 4
        for shape in (((c, w, 1), (w, w, 3), (w, n, 1)) if bottleneck else ((c, n, 3), (n, n, 3))):
            add(*shape)
        if bottleneck and c != n:
            add(c, n, 1)
    ps.append(dense(2048, 1000) if bottleneck else dense(64, 10))

    def forward(ps, bs, x, key):
        entries, new = iter(zip(ps, bs)), []

        def conv_bn(x, stride=1):
            p, (mean, var) = next(entries)
            x = conv(p, x, stride, p["w"].shape[-1] // 2)
            m, v = x.mean((0, 2, 3)), x.var((0, 2, 3))
            n = x.shape[0] * x.shape[2] * x.shape[3]
            new.append((0.9 * mean + 0.1 * m, 0.9 * var + 0.1 * v * n / (n - 1)))
            wide = lambda a: a[None, :, None, None]
            return (x - wide(m)) * wide(p["g"] / jnp.sqrt(v + 1e-5)) + wide(p["s"])

        x = nn.relu(conv_bn(x, 2 if bottleneck else 1))
        x = pool(x, 3, 2, 1) if bottleneck else x
        for c, n, s in stages(kind):
            if bottleneck:
                y = conv_bn(nn.relu(conv_bn(nn.relu(conv_bn(x)), s)))
                x = conv_bn(x, s) if c != n else x
            else:
                y = conv_bn(nn.relu(conv_bn(x, s)))
                x = jnp.pad(x[:, :, ::2, ::2], ((0, 0), (0, n - c), (0, 0), (0, 0))) if c != n else x
            x = nn.relu(x + y)
        return linear(ps[-1], x.mean((2, 3))), new
    return ps, bs, forward


def jax_step(o, data_dir):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import numpy as np
    import optax
    jax.config.update("jax_default_matmul_precision", "highest")
    device, = jax.devices("gpu")
    jnp = jax.numpy
    x, y, graph = minibatch(np, o, data_dir)
    x, y = jax.device_put(x, device), jax.device_put(y.astype(np.int32), device)
    graph = graph and [jax.device_put(g.astype(np.int32) if g.dtype == np.int64 else g, device)
                       for g in graph]
    ps, bs, forward = jax_model(jax, o, graph)
    ps, bs = jax.device_put((ps, bs), device)
    name, lr, extra = o["opt"]
    optimizer = {"sgd": lambda: optax.sgd(lr, momentum=extra or None),
                 "adam": lambda: optax.chain(optax.add_decayed_weights(extra), optax.adam(lr))
                 if extra else optax.adam(lr),
                 "adamw": lambda: optax.adamw(lr, weight_decay=extra)}[name]()

    def objective(ps, bs, x, y, key):
        logits, bs = forward(ps, bs, x, key)
        losses = optax.softmax_cross_entropy_with_integer_labels(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        return losses.mean(), bs

    def update(ps, bs, os_, x, y, key):
        key, now = jax.random.split(key)
        (loss, bs), grads = jax.value_and_grad(objective, has_aux=True)(ps, bs, x, y, now)
        change, os_ = optimizer.update(grads, os_, ps)
        return optax.apply_updates(ps, change), bs, os_, key, loss

    update = jax.jit(update, donate_argnums=(0, 1, 2))
    state = [ps, bs, jax.jit(optimizer.init)(ps), jax.random.PRNGKey(0)]
    count = sum(p.size for p in jax.tree_util.tree_leaves(ps))

    def step():
        *state[:], loss = update(*state[:3], x, y, state[3])
        return loss

    return (step, lambda: jax.block_until_ready(state),
            lambda: device.memory_stats()["peak_bytes_in_use"], count, jax.__version__)


# ---- one run ----

def worker(a):
    o = CASES[a.case][1]
    if a.framework == "jax":
        step, sync, peak, count, version = jax_step(o, a.data_dir)
    else:
        step, sync, peak, count, version = torch_step(o, a.framework == "torch-compile", a.data_dir)
    read = o.get("read_loss", False)
    first = float(step())
    for _ in range(a.warmup - 1):
        step()
    sync()
    times, start = [], time.perf_counter()
    while len(times) < a.steps and (len(times) < 5 or time.perf_counter() - start < 60):
        t0 = time.perf_counter_ns()
        loss = step()
        if read:
            float(loss)
        sync()
        times.append(time.perf_counter_ns() - t0)
    memory = peak()
    print(json.dumps({"stepNs": times, "peakBytes": memory, "lossFirst": first,
                      "lossLast": float(step()), "paramCount": count, "version": version}), flush=True)


def run(a):
    import numpy as np
    os.makedirs(a.out, exist_ok=True)
    python = dict(p.split("=", 1) for p in a.python)
    machine, env = apps.hardware("gpu"), dict(os.environ)
    order, own = os.path.join(a.out, "order.u32"), os.path.join(a.out, "metrics")
    names = {a.data_dir: "DATA", order: "ORDER", own: "OUT",
             os.path.abspath(__file__): "scripts/bench/steps.py"}
    paths = {"DATA": a.data_dir, "ORDER": order}
    cases = a.cases.split(",") if a.cases else list(CASES)
    with open(os.path.join(a.out, "results-steps.jsonl"), "a") as res, \
            open(os.path.join(a.out, "log-steps.txt"), "a") as log:
        for case in cases * a.rounds:
            for framework in a.frameworks.split(","):
                written = None
                if framework == "torchlean":
                    words = [paths.get(w, w) for w in CASES[case][0]]
                    cmd = [a.torchlean, *words, *protocol(words[0], a.warmup, a.steps, own)]
                    if own in cmd:
                        written = os.path.join(own, "result.json")
                    if order in cmd:  # the first minibatches of a permutation of AG News
                        np.random.default_rng(0).permutation(120000)[
                            :128 * (20 + a.steps)].astype("<u4").tofile(order)
                else:
                    cmd = [python.get(framework, sys.executable), "-I", os.path.abspath(__file__),
                           "worker", framework, case, "--data-dir", a.data_dir, "--warmup",
                           str(a.warmup), "--steps", str(a.steps)]
                rec = apps.run_cases(cmd, env, a.timeout, log, a.max_busy, written)[-1]
                rec = {k: rec[k] for k in ("stepNs", "step_ms_median", "timed_updates", "peakBytes",
                                           "lossFirst", "lossLast", "paramCount", "version", "torch",
                                           "error", "wall_s") if k in rec}
                rec.update(case=case, framework=framework, hardware=machine, device="cuda",
                           command=apps.portable(cmd, names),
                           utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                res.write(json.dumps(rec) + "\n")
                res.flush()
                print(case, framework, describe(rec), flush=True)


def median_ms(rec):
    """The median step of a run in milliseconds, or none if it failed."""
    if rec.get("stepNs"):
        return statistics.median(rec["stepNs"]) / 1e6
    return rec.get("step_ms_median")


def describe(rec):
    if median_ms(rec) is None:
        return rec.get("error", "no step")[-200:]
    memory = f", {rec['peakBytes'] / 2**30:.2f} GiB" if rec.get("peakBytes") else ""
    loss = f", loss {rec['lossFirst']:.3f} to {rec['lossLast']:.3f}" if "lossLast" in rec else ""
    return f"{median_ms(rec):.4g} ms{memory}{loss}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("torchlean")
    r.add_argument("out")
    r.add_argument("--cases")
    r.add_argument("--frameworks", default="torchlean,torch,torch-compile,jax")
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--python", action="append", default=[], metavar="FRAMEWORK=PATH",
                   help="the Python that has the framework (default: this one)")
    r.add_argument("--data-dir", default="data", help="the folder that holds cora and ag_news")
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--max-busy", type=float, default=50,
                   help="start a run only while the box is at most this busy (percent)")
    r.add_argument("--warmup", type=int, default=20)
    r.add_argument("--steps", type=int, default=100)
    w = sub.add_parser("worker")
    w.add_argument("framework", choices=["torch", "torch-compile", "jax"])
    w.add_argument("case", choices=list(CASES))
    w.add_argument("--data-dir", default="data")
    w.add_argument("--warmup", type=int, default=20)
    w.add_argument("--steps", type=int, default=100)
    a = p.parse_args()
    {"run": run, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
