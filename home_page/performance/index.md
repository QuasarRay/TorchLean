---
title: Performance
---

# Performance

So, how fast is TorchLean? We timed eleven tensor programs and ten training steps against PyTorch,
`torch.compile`, JAX, TensorFlow, CuPy, NumPy and NetworkX. tl;dr:
on a GPU we match eager PyTorch on most of them. The compilers that fuse a whole program (JAX above
all) are quite a bit faster than both of us. A long running sum and a GRU are rather slow, and our own
CPU loops lose everywhere.

## Tensor programs

A heat equation, an N-body step, an FFT, a linear solve, PageRank and so on: programs that have little
to do with neural networks. Each is written once per framework, operator for operator, and reads the
same inputs in binary32.

<figure class="media-slab">
  <img src="{{ '/assets/media/figures/programs.svg' | relative_url }}" alt="Time of eleven programs at their largest size divided by PyTorch's, on a log axis, in TorchLean, torch.compile, JAX, TensorFlow, CuPy, NumPy with SciPy, and NetworkX. On the GPU TorchLean takes 0.84 to 1.5 times PyTorch's time on eight programs, 3.0 on PageRank and 7.7 on the running sum, while JAX, TensorFlow and torch.compile take 0.1 to 0.3 on the heat equation and the N-body step. On the CPU TorchLean takes 0.53 to 1.7 times PyTorch's time on LibTorch, and 15 to 782 times on its Lean loops." loading="lazy"/>
  <figcaption>Figure 1. Median time of each program at its largest size, divided by PyTorch's. On the CPU
  PyTorch, and TorchLean on LibTorch, get the faster of one thread and eight. A dash is a program we
  don't run there, or one that would take minutes.</figcaption>
</figure>

**On the GPU** we're within a factor of two of PyTorch on 26 of the 30 cases, and at the largest size we
match it on the matrix products: 0.43 ms against 0.44 for the batched one, since it's the same cuBLAS
underneath. Very small programs pay for our bookkeeping. A 256 × 256 product is 0.06 ms against 0.04.
There's no linear solve on the GPU yet.

The interesting rows are the heat equation and the N-body step. JAX takes 0.40 ms for ten time steps on
a 2048 × 2048 grid, `torch.compile` 0.60, and we take 4.9. Why? They compile the program as a
whole and fuse its operators, so most intermediate tensors never reach memory. PyTorch in eager mode,
CuPy and we launch the operators one after another. For a single matrix product there's nothing to
fuse, and everyone ends up in about the same place.

The running sum is the outlier, 7.7 times slower than PyTorch at ten million entries. The reason is the
order of the additions. We keep the left fold that the program declares, and PyTorch adds in whichever
order is fastest. Scatters are the same story: PageRank adds the edges of each node in order, and
PyTorch uses atomic additions. A faster running sum needs a different declared order.

**On the CPU**, our loops are 15 to 782 times slower at the largest size. Oof. They're plain Lean, one
scalar at a time, and proved to compute their definitions at every scalar type. (The FFT is the
exception. It runs a fast transform in binary64, which we test against the definition and haven't
proved.) A product of two 4096 × 4096 matrices would take them about eight minutes, so we skipped it.
PyTorch calls MKL, which is vectorized, blocked for the caches and the result of decades of excellent
work. We aren't going to beat it with a loop.

We don't have to, though. With `--device libtorch` the same programs run on LibTorch's CPU kernels, and
at the largest size all ten that have a LibTorch route are within a factor of two of PyTorch. That big
matrix product takes 257 ms against 272, and a running sum of ten million entries 61 ms against 37. It's
opt-in, since those kernels are trusted and our loops are proved.
[Installation]({{ '/installation/' | relative_url }}) says how to build it.

The fusing compilers win on the CPU too: `torch.compile` runs the heat equation six times faster than
eager PyTorch, and JAX the N-body step almost eight times. And NetworkX? It takes 32 s for five
PageRank iterations on a million nodes, in binary64 and from a graph of Python dictionaries. Our loops
need 39.

<details markdown="1">
<summary>Times in milliseconds, for each size</summary>

<!-- programs:start (scripts/figures.py writes this part) -->

**On the GPU**

| Program | TorchLean | PyTorch | torch.compile | JAX | TensorFlow | CuPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sort | 0.170 / 0.447 / 2.63 | 0.249 / 0.434 / 1.75 | 0.354 / 0.592 / 1.90 | 0.294 / 0.513 / 1.34 | 0.664 / 0.646 / 1.88 | 0.216 / 0.305 / 1.17 |
| N-body step | 0.219 / 0.470 / 3.10 | 0.270 / 0.395 / 2.11 | 0.226 / 0.0964 / 0.370 | 0.198 / 0.154 / 0.214 | 0.526 / 0.496 / 0.541 | 0.495 / 0.466 / 2.40 |
| Real FFT | 0.0520 / 0.0520 / 0.0755 | 0.0524 / 0.0449 / 0.0586 | 0.215 / 0.195 / 0.378 | 0.241 / 0.175 / 0.152 | 0.649 / 0.583 / 0.509 | 0.0711 / 0.0690 / 0.0844 |
| Matrix product | 0.0601 / 0.236 / 7.50 | 0.0375 / 0.182 / 8.98 | 0.108 / 0.256 / 9.32 | 0.0867 / 0.351 / 7.95 | 0.450 / 0.769 / 8.11 | 0.0399 / 0.184 / 7.36 |
| Batched product | 0.0467 / 0.0866 / 0.431 | 0.0415 / 0.0789 / 0.438 | 0.240 / 0.136 / 0.516 | 0.127 / 0.189 / 0.443 | 0.881 / 0.682 / 0.966 | 0.0405 / 0.0621 / 0.339 |
| Monte Carlo | 0.123 / 0.156 / 0.511 | 0.128 / 0.128 / 0.389 | 0.246 / 0.235 / 0.336 | 0.127 / 0.169 / 0.253 | 0.396 / 0.482 / 0.476 | 0.206 / 0.208 / 0.351 |
| Heat equation | 1.54 / 2.02 / 4.88 | 2.06 / 3.62 / 3.41 | 0.164 / 0.216 / 0.600 | 0.124 / 0.176 / 0.400 | 0.611 / 0.684 / 0.513 | 5.07 / 4.93 / 4.71 |
| Gaussian blur | 0.0671 / 0.181 / 0.508 | 0.0345 / 0.123 / 0.442 | 0.207 / 0.210 / 0.542 | 0.174 / 0.225 / 0.267 | 0.608 / 0.732 / 0.523 | 0.0606 / 0.157 / 0.508 |
| PageRank | 0.766 / 1.10 / 4.79 | 0.552 / 0.587 / 1.59 | 0.646 / 0.445 / 1.62 | 0.242 / 0.299 / 1.65 | 0.573 / 0.852 / 1.52 | 1.60 / 1.64 / 2.63 |
| Running sum | 0.194 / 0.419 / 1.15 | 0.0621 / 0.0498 / 0.150 | 0.129 / 0.145 / 0.312 | 0.221 / 0.173 / 0.332 | 0.613 / 0.607 / 0.532 | 0.128 / 0.111 / 0.221 |
| Dense solve | – | 0.387 / 0.475 / 1.25 | 0.462 / 0.872 / 1.55 | 0.222 / 0.436 / 1.01 | 1.59 / 5.31 / 25.2 | 0.653 / 0.470 / 1.57 |

**On the CPU**

| Program | Lean loops | TorchLean, LibTorch | PyTorch | torch.compile | JAX | TensorFlow | NumPy, SciPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sort | 339 / 6,406 / 75,940 | 18.7 / 241 / 2,900 | 8.50 / 116 / 1,680 | 17.3 / 155 / 1,564 | 21.2 / 217 / 2,303 | 29.0 / 339 / 3,904 | 18.7 / 138 / 1,770 |
| N-body step | 392 / 1,976 / 30,190 | 1.58 / 20.8 / 641 | 1.36 / 11.8 / 375 | 0.973 / 1.30 / 40.5 | 0.901 / 3.25 / 47.9 | 1.13 / 4.13 / 49.6 | 4.97 / 79.1 / 1,134 |
| Real FFT | 22.2 / 97.8 / 498 | 0.0953 / 0.683 / 2.13 | 0.0706 / 0.155 / 1.49 | 9.03 / 9.92 / 9.34 | 0.141 / 0.439 / 3.52 | 1.10 / 1.52 / 6.41 | 0.106 / 0.281 / 3.64 |
| Matrix product | 57.2 / 7,877 / – | 0.750 / 5.09 / 257 | 0.411 / 3.66 / 272 | 0.104 / 3.97 / 241 | 0.358 / 4.73 / 281 | 0.970 / 6.76 / 259 | 0.141 / 4.13 / 226 |
| Batched product | 113 / 377 / 3,449 | 0.385 / 0.736 / 16.6 | 0.265 / 0.490 / 17.4 | 8.32 / 8.98 / 14.4 | 0.347 / 0.497 / 9.41 | 0.653 / 2.76 / 12.2 | 0.254 / 2.00 / 12.7 |
| Monte Carlo | 36.3 / 402 / 3,798 | 0.497 / 16.2 / 96.8 | 1.55 / 7.09 / 182 | 12.3 / 2.20 / 31.6 | 1.58 / 4.24 / 88.6 | 0.972 / 3.72 / 40.8 | 0.403 / 9.03 / 94.7 |
| Heat equation | 42.8 / 710 / 7,132 | 13.8 / 60.9 / 337 | 2.45 / 52.9 / 489 | 0.608 / 15.5 / 78.8 | 12.2 / 236 / 1,023 | 13.5 / 327 / 1,095 | 3.08 / 106 / 1,831 |
| Gaussian blur | 47.2 / 668 / 2,821 | 0.702 / 64.4 / 186 | 2.14 / 53.8 / 194 | 25.2 / 5.80 / 63.7 | 10.9 / 100 / 327 | 7.99 / 71.8 / 280 | 5.40 / 98.5 / 544 |
| PageRank | 263 / 3,685 / 39,220 | 4.23 / 24.6 / 527 | 1.81 / 30.8 / 635 | 1.82 / 81.6 / 639 | 1.48 / 13.8 / 365 | 2.13 / 14.7 / 430 | 2.48 / 34.3 / 774 |
| Running sum | 29.8 / 321 / 3,784 | 0.577 / 7.48 / 61.1 | 0.164 / 1.51 / 37.4 | 12.1 / 2.32 / 49.4 | 0.824 / 3.41 / 59.4 | 0.876 / 4.35 / 65.4 | 0.283 / 3.11 / 41.0 |
| Dense solve | 0.615 / 19.8 / 3,898 | – | 0.133 / 0.432 / 4.98 | 19.8 / 0.824 / 7.29 | 0.0645 / 0.415 / 17.6 | 1.68 / 17.0 / 83.2 | 0.0967 / 0.629 / 16.2 |

NetworkX takes 153 / 2,444 / 31,550 on PageRank.

<!-- programs:end -->

One NVIDIA A100-SXM4-80GB, or eight cores of an Intel Xeon Platinum 8275CL. The programs and their
sizes are in
[`TorchLeanExamples/Bench/Apps`](https://github.com/lean-dojo/TorchLean/tree/main/TorchLeanExamples/Bench/Apps),
and [`scripts/bench/apps.py`](https://github.com/lean-dojo/TorchLean/blob/main/scripts/bench/apps.py)
runs them. Small programs that take around 10 ms on the CPU, such as the FFT under `torch.compile`,
probably spend most of it waiting for a core that something else was using.

</details>

## Training steps

What about the thing most people use PyTorch for? A step here is the forward pass, the loss, the
backward pass and the optimizer's update, on one A100.

<figure class="media-slab">
  <img src="{{ '/assets/media/figures/training.svg' | relative_url }}" alt="Time of ten training steps divided by eager PyTorch's, on a log axis. TorchLean: MLP 0.51, LeNet-5 0.72, two GPTs 0.89 and 0.92, GAT 0.90, a CNN 0.95, a ViT 1.03, GCN 1.8, a character CNN 2.1 and a GRU 9.6. JAX is between 0.09 and 0.81, and 1.5 on the GRU. With torch.compile PyTorch is faster than TorchLean on five of the seven steps we timed it on." loading="lazy"/>
  <figcaption>Figure 2. Median time of a training step divided by PyTorch's in eager mode, with the
  times on the right. A dash is one we haven't timed.</figcaption>
</figure>

On the MLP we take 0.81 ms against 1.57 in eager mode. Nice! What helps is replay, which is on by
default. We record the native calls of a step once and launch them again as CUDA graphs, so the host
has little left to do. PyTorch in eager mode goes through Python for every operation, and that matters
most when the kernels are tiny. On the two GPTs, the GAT, the ViT and the CNN we match it.

And then there's JAX. One `jax.jit` around the whole step makes it 1.8 to 13 times faster than us, and
faster than PyTorch on nine of the ten. Very cool work. Replay launches the kernels of a step without
fusing them, and that costs the most when they're small. `torch.compile` also beats us on the larger
GPT (5.42 ms against our 6.61), the ViT, the character CNN and both graph networks. PyTorch's
Transformers use its fused attention here. We compose attention from matrix products, so there's room
left.

Where do we lose to eager PyTorch? The GRU takes 13.1 ms against 1.37, since we run one cell per time
step and PyTorch calls a single cuDNN kernel for the whole sequence. The character CNN is 2.1 times
slower, but its step also does more: it uploads a new batch of texts and turns the characters into
one-hot rows on the GPU, 9 million values, where the PyTorch and JAX steps start from a ready batch. The machine
had other work to do while I timed all this, on the CPU in particular, so each PyTorch time is the
faster of two sessions, and I wouldn't read much into differences of 20%.

<!-- scale:start (scripts/figures.py writes this part) -->

GPT-2, ViT-B/16 and ResNet-50 at their published sizes aren't in the plot yet, and neither are the
programs one size up. [`scripts/bench/scale`](https://github.com/lean-dojo/TorchLean/tree/main/scripts/bench/scale)
has the commands that time them in every framework and add them to this page.

<!-- scale:end -->

## CPU workloads

The commands below run under `scripts/bench/bench.py`. Each repetition runs one command and records
its user and system CPU time, its wall time and the largest resident set of its process tree. The
instruction count is the number of user-space instructions of that tree, read from hardware
counters with `perf_event_open`. The runs below were restricted to 4 of the machine's cores.

<!-- runtime-bench:start (scripts/docs/runtime_bench.py renders this section) -->
<div class="performance-dashboard">
  <section class="performance-panel" aria-labelledby="performance-runtime-title">
    <h2 id="performance-runtime-title">Runtime benchmarks</h2>
    <p class="performance-panel-intro">
      We ran each command 5 times. The table shows the medians. CPU times varied by at most 5.8%.
      Instruction counts varied by less than 0.01%.
    </p>
    <div class="performance-table-wrap">
      <table class="performance-table">
        <thead>
          <tr>
            <th scope="col">Benchmark</th>
            <th scope="col">Workload</th>
            <th scope="col">Instructions</th>
            <th scope="col">CPU time</th>
            <th scope="col">Wall time</th>
            <th scope="col">Peak memory</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>qs_mlp_ieee</code></td>
            <td>the quickstart MLP's training loop and Adam in FloatLib binary32</td>
            <td>35.0 billion</td>
            <td>4.15 s</td>
            <td>4.16 s</td>
            <td>83 MiB</td>
          </tr>
          <tr>
            <td><code>gpt2</code></td>
            <td>a byte-level GPT on Tiny Shakespeare</td>
            <td>82.4 billion</td>
            <td>8.72 s</td>
            <td>8.72 s</td>
            <td>95 MiB</td>
          </tr>
          <tr>
            <td><code>crown_query</code></td>
            <td>exact-rational CROWN bounds of a 24-48-48-48-8 ReLU chain</td>
            <td>67.0 billion</td>
            <td>7.25 s</td>
            <td>7.25 s</td>
            <td>102 MiB</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="performance-chart-caption">
      Measured on 2026-12-07 with Lean 4.36.0 on Intel(R) Xeon(R) Platinum 8275CL CPU @ 3.00GHz.
    </p>
    <details>
      <summary>Commands</summary>
      <ul>
        <li><code>torchlean quickstart_mlp --device cpu --arithmetic ieee --steps 5000 --seed
          0</code></li>
        <li><code>torchlean gpt2 --device cpu --data-file data/real/text/tiny_shakespeare.txt
          --steps 400 --log false --seed 0</code></li>
        <li><code>verify crown-query q-24-48x3-8.json</code></li>
      </ul>
    </details>
  </section>
</div>
<!-- runtime-bench:end -->

## Building this site

We also track how long it takes to [build this site on GitHub
Actions](https://github.com/lean-dojo/TorchLean/actions/workflows/blueprint.yml).

<div class="performance-dashboard" id="performance-dashboard">
  <div class="performance-notice" id="performance-notice" role="status" aria-live="polite">
    Loading build times…
  </div>

  <section class="performance-panel" aria-labelledby="performance-latest-title">
    <div class="performance-section-head">
      <div>
        <h2 id="performance-latest-title">Latest build</h2>
        <p class="performance-panel-intro">
          Times for the latest successful site build.
        </p>
      </div>
      <div class="performance-latest" id="performance-latest"></div>
    </div>
    <div class="performance-card-grid" id="performance-cards">
      <div class="performance-loading">Loading timings…</div>
    </div>
  </section>

  <section class="performance-panel" aria-labelledby="performance-history-title">
    <div class="performance-chart-head">
      <div>
        <h2 id="performance-history-title">Recent builds</h2>
        <p class="performance-panel-intro">
          Successful documentation builds on <code>main</code>. Some runs reuse the API reference and guide.
        </p>
      </div>
      <label for="performance-metric">
        Metric
        <select id="performance-metric">
          <option value="api">API documentation</option>
          <option value="guide">Verso guide</option>
          <option value="website" selected>Website assembly</option>
          <option value="links">Website links and anchors</option>
          <option value="total">Complete build job</option>
        </select>
      </label>
    </div>
    <div class="performance-chart" id="performance-chart">
      <div class="performance-loading">Loading chart…</div>
    </div>
    <p class="performance-chart-caption" id="performance-chart-caption"></p>
  </section>

  <section class="performance-panel" aria-labelledby="performance-runs-title">
    <h2 id="performance-runs-title">Builds</h2>
    <div class="performance-table-wrap">
      <table class="performance-table">
        <thead>
          <tr>
            <th scope="col">Commit</th>
            <th scope="col">Date</th>
            <th scope="col">API docs</th>
            <th scope="col">Guide</th>
            <th scope="col">Website</th>
            <th scope="col">Complete job</th>
          </tr>
        </thead>
        <tbody id="performance-runs">
          <tr><td colspan="6">Loading recent runs…</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</div>

<script>
(() => {
  "use strict";

  const repository = "lean-dojo/TorchLean";
  const timingsUrl = {{ '/assets/ci-timings.json' | relative_url | jsonify }};

  const metrics = {
    api: { label: "API documentation", step: "Build project API documentation" },
    guide: { label: "Verso guide", step: "Build Verso guide from `home_page/blueprint`" },
    website: { label: "Website assembly", step: "Build website using Jekyll" },
    links: { label: "Website links and anchors", step: "Check generated links and anchors" },
    total: { label: "Complete build job", step: null },
  };

  const notice = document.getElementById("performance-notice");
  const cards = document.getElementById("performance-cards");
  const latestMeta = document.getElementById("performance-latest");
  const chart = document.getElementById("performance-chart");
  const chartCaption = document.getElementById("performance-chart-caption");
  const metricSelect = document.getElementById("performance-metric");
  const runsBody = document.getElementById("performance-runs");
  let currentRecords = [];

  const durationSeconds = (start, finish) => {
    const begin = Date.parse(start);
    const end = Date.parse(finish);
    if (!Number.isFinite(begin) || !Number.isFinite(end) || end < begin) return null;
    return (end - begin) / 1000;
  };

  const stepSeconds = (job, metric) => {
    const step = (job.steps || []).find(candidate => candidate.name === metric.step);
    return step ? durationSeconds(step.started_at, step.completed_at) : null;
  };

  const formatDuration = seconds => {
    if (!Number.isFinite(seconds)) return "n/a";
    const rounded = Math.max(0, Math.round(seconds));
    const hours = Math.floor(rounded / 3600);
    const minutes = Math.floor((rounded % 3600) / 60);
    const remainder = rounded % 60;
    if (hours > 0) return `${hours} h ${minutes} min`;
    if (minutes > 0) return `${minutes} min ${remainder} s`;
    return `${remainder} s`;
  };

  const shortDuration = seconds => {
    if (!Number.isFinite(seconds)) return "n/a";
    const rounded = Math.max(0, Math.round(seconds));
    const hours = Math.floor(rounded / 3600);
    const minutes = Math.floor((rounded % 3600) / 60);
    const remainder = rounded % 60;
    if (hours > 0) return `${hours}h ${minutes}m`;
    if (minutes > 0) return `${minutes}m ${remainder}s`;
    return `${rounded}s`;
  };

  const formatDate = iso => new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(new Date(iso));

  const setNotice = (message, kind = "normal") => {
    notice.textContent = message;
    notice.dataset.kind = kind;
    notice.hidden = message === "";
  };

  const loadRecords = async () => {
    const response = await fetch(timingsUrl);
    if (!response.ok) throw new Error(`Timing snapshot returned HTTP ${response.status}`);
    const snapshot = await response.json();
    if (snapshot.repository !== repository || snapshot.workflow !== "blueprint.yml" ||
        !Array.isArray(snapshot.runs) ||
        !Number.isFinite(Date.parse(snapshot.generatedAt))) {
      throw new Error("Invalid CI timing snapshot");
    }
    const records = snapshot.runs.map(run => {
      const job = run.job;
      if (!job) return null;
      const durations = { total: durationSeconds(job.started_at, job.completed_at) };
      for (const [key, metric] of Object.entries(metrics)) {
        if (metric.step) durations[key] = stepSeconds(job, metric);
      }
      return {
        id: run.id,
        sha: run.head_sha,
        title: run.display_title || run.head_commit?.message || "TorchLean CI run",
        url: run.html_url,
        startedAt: job.started_at || run.run_started_at,
        durations,
      };
    });
    return {
      generatedAt: snapshot.generatedAt,
      records: records.filter(record => record !== null)
        .sort((left, right) => Date.parse(left.startedAt) - Date.parse(right.startedAt)),
    };
  };

  const trend = (current, previous) => {
    if (!Number.isFinite(current) || !Number.isFinite(previous) || previous === 0) {
      return { text: "Waiting for another run", direction: "flat" };
    }
    const change = ((current - previous) / previous) * 100;
    if (Math.abs(change) < 0.1) return { text: "Less than 0.1% change", direction: "flat" };
    return {
      text: `${change < 0 ? "↓" : "↑"} ${Math.abs(change).toFixed(1)}% from previous`,
      direction: change < 0 ? "shorter" : "longer",
    };
  };

  const renderCards = records => {
    const latest = records.at(-1);
    const previous = records.at(-2);
    const sameBuildSteps = ["api", "guide"].every(key =>
      Number.isFinite(latest.durations[key]) === Number.isFinite(previous?.durations[key]));
    cards.replaceChildren();
    for (const key of ["api", "guide", "website", "total"]) {
      const card = document.createElement("div");
      card.className = "performance-card";

      const value = document.createElement("div");
      value.className = "performance-value";
      value.textContent = latest.durations[key] == null ? "Reused" : formatDuration(latest.durations[key]);

      const label = document.createElement("div");
      label.className = "performance-label";
      label.textContent = metrics[key].label;

      const comparison = trend(latest.durations[key], previous?.durations[key]);
      const change = document.createElement("div");
      change.className = "performance-trend";
      change.dataset.direction = comparison.direction;
      change.textContent = comparison.text;

      card.append(value, label);
      if (latest.durations[key] != null && (key !== "total" || sameBuildSteps)) {
        card.append(change);
      }
      cards.append(card);
    }

    latestMeta.replaceChildren();
    const link = document.createElement("a");
    link.href = latest.url;
    link.textContent = latest.sha.slice(0, 7);
    link.title = latest.title;
    const date = document.createElement("span");
    date.textContent = formatDate(latest.startedAt);
    latestMeta.append("Commit ", link, date);
  };

  const svgNode = (name, attributes = {}, text = null) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== null) node.textContent = text;
    return node;
  };

  const renderChart = (records, metricKey) => {
    chart.replaceChildren();
    const valid = records.filter(record => Number.isFinite(record.durations[metricKey]));
    if (valid.length === 0) {
      const empty = document.createElement("div");
      empty.className = "performance-loading";
      empty.textContent = "This CI step has no timing data yet.";
      chart.append(empty);
      chartCaption.textContent = "";
      return;
    }

    const width = 820;
    const height = 280;
    const margin = { top: 22, right: 24, bottom: 48, left: 76 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const values = valid.map(record => record.durations[metricKey]);
    const rawMin = Math.min(...values);
    const rawMax = Math.max(...values);
    const spread = Math.max(rawMax - rawMin, rawMax * 0.08, 1);
    const minimum = Math.max(0, rawMin - spread * 0.35);
    const maximum = rawMax + spread * 0.35;
    const range = Math.max(maximum - minimum, 1);
    const x = index => margin.left +
      (valid.length === 1 ? plotWidth / 2 : (index / (valid.length - 1)) * plotWidth);
    const y = value => margin.top + ((maximum - value) / range) * plotHeight;

    // Native SVG keeps the page responsive without shipping a charting dependency.
    const svg = svgNode("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `${metrics[metricKey].label} timing across ${valid.length} successful CI runs`,
    });

    for (let tick = 0; tick <= 4; tick += 1) {
      const value = maximum - (tick / 4) * range;
      const position = margin.top + (tick / 4) * plotHeight;
      svg.append(svgNode("line", {
        class: "performance-chart-grid",
        x1: margin.left,
        x2: width - margin.right,
        y1: position,
        y2: position,
      }));
      svg.append(svgNode("text", {
        class: "performance-chart-axis",
        x: margin.left - 12,
        y: position + 4,
        "text-anchor": "end",
      }, shortDuration(value)));
    }

    const points = valid.map((record, index) => `${x(index)},${y(record.durations[metricKey])}`);
    svg.append(svgNode("polyline", {
      class: "performance-chart-line",
      points: points.join(" "),
    }));

    valid.forEach((record, index) => {
      const point = svgNode("circle", {
        class: "performance-chart-point",
        cx: x(index),
        cy: y(record.durations[metricKey]),
        r: 5,
      });
      point.append(svgNode("title", {},
        `${record.sha.slice(0, 7)}: ${formatDuration(record.durations[metricKey])}`));
      svg.append(point);

      if (valid.length <= 5 || index === 0 || index === valid.length - 1 || index % 2 === 0) {
        svg.append(svgNode("text", {
          class: "performance-chart-axis performance-chart-commit",
          x: x(index),
          y: height - 18,
          "text-anchor": "middle",
        }, record.sha.slice(0, 7)));
      }
    });

    chart.append(svg);
    chartCaption.textContent =
      `${metrics[metricKey].label} wall-clock time. Lower values mean the CI step finished sooner.`;
  };

  const renderTable = records => {
    runsBody.replaceChildren();
    for (const record of [...records].reverse()) {
      const row = document.createElement("tr");
      const commitCell = document.createElement("td");
      const link = document.createElement("a");
      link.href = record.url;
      link.textContent = record.sha.slice(0, 7);
      link.title = record.title;
      commitCell.append(link);
      row.append(commitCell);

      const values = [
        formatDate(record.startedAt),
        ...["api", "guide", "website"].map(key => formatDuration(record.durations[key])),
        formatDuration(record.durations.total),
      ];
      for (const value of values) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }
      runsBody.append(row);
    }
  };

  const render = records => {
    if (!records.length) throw new Error("No successful main-branch CI runs were found");
    // Check the snapshot before using its records in the chart and run links.
    for (const record of records) {
      if (!record || !record.durations ||
          typeof record.sha !== "string" || typeof record.url !== "string" ||
          !Number.isFinite(Date.parse(record.startedAt))) {
        throw new Error("Invalid CI timing record");
      }
    }
    currentRecords = records;
    renderCards(records);
    renderChart(records, metricSelect.value);
    renderTable(records);
  };

  metricSelect.addEventListener("change", () => renderChart(currentRecords, metricSelect.value));

  loadRecords()
    .then(({ records, generatedAt }) => {
      render(records);
      setNotice(`Timing data updated ${formatDate(generatedAt)}.`);
    })
    .catch(() => {
      setNotice("The saved timing data could not be loaded. Use the source-runs link above to view CI on GitHub.", "error");
      cards.innerHTML = '<div class="performance-loading">Timing data is unavailable.</div>';
      chart.innerHTML = '<div class="performance-loading">Chart data is unavailable.</div>';
      runsBody.innerHTML = '<tr><td colspan="6">Run history is unavailable.</td></tr>';
    });
})();
</script>
