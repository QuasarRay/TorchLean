# TorchLean at scale, on your own GPU

`run.sh` times the training steps of GPT-2 (small, medium and large), ViT-B/16 and ResNet-50, and the
programs of `bench_apps` one size above those of the performance page, in TorchLean, PyTorch (eager and `torch.compile`),
JAX, TensorFlow, CuPy, NumPy with SciPy, and NetworkX. Then it draws the plots of the performance page.

You need a Linux machine with an NVIDIA GPU and the driver of CUDA 13, and the toolkit that the
[installation page](../../../home_page/installation/index.md) puts together for the CUDA build. We
sized the largest cases for a card with 80 GB. One that doesn't fit is recorded with its error, and
gets no mark in the plots.

On an A100 with 80 GB we have run the three large training steps of `check`, in TorchLean and in
PyTorch. We have not run the other stages at these sizes.

```bash
export ENVS=$HOME/torchlean-bench          # the Python environments, and the results in $ENVS/out
scripts/bench/scale/run.sh setup
scripts/bench/scale/run.sh data            # Cora and AG News, for three of the small steps
source $ENVS/torch/bin/activate            # then the exports of the installation page
scripts/bench/scale/run.sh build
export CUDA_VISIBLE_DEVICES=0
scripts/bench/scale/run.sh check           # five steps of the three large models, and the smallest programs
scripts/bench/scale/run.sh gpu
scripts/bench/scale/run.sh steps
CORES=0-7 scripts/bench/scale/run.sh cpu
scripts/bench/scale/run.sh draw --machine
```

On a cluster, put the commands from `check` to `cpu` in a batch job with one GPU, 16 cores and 128 GB,
and don't share the node: the CPU times and the small GPU programs move with every neighbor. `setup`,
`data` and `build` need the network.

`setup` runs these lines, one environment each, since the three frameworks want different CUDA wheels:

```bash
pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130; pip install numpy scipy pyarrow matplotlib==3.11.0
pip install "jax[cuda13]==0.12.2" optax cupy-cuda13x==14.3.0 numpy scipy networkx==3.7
pip install "tensorflow[and-cuda]==2.22.1"
```

## What each run writes

| Command | Raw records in `$OUT` | Rows of `home_page/assets/data/bench.json` | Plots |
| --- | --- | --- | --- |
| `gpu` | `results-gpu.jsonl` | `program`, device `cuda`: `ms`, `runs` | `programs.svg`, `kernels-scan-sort.svg`, `programs-scale.svg` |
| `steps` | `results-steps.jsonl` | `training`: `ms`, `peak_gib`, `runs`, or the `error` | `training.svg`, `training-scale.svg` |
| `cpu` | `results-cpu.jsonl` | `program`, device `cpu`, or `libtorch` for TorchLean on LibTorch | `programs.svg`, `programs-scale.svg` |

`draw` saves the medians with the commit, the date and the command, one row per name, size,
framework and device, and replaces the rows that it has again. Then `scripts/figures.py` draws every
plot from the data file. The two plots at scale and their place on the performance page appear with
their first rows. The file holds the times of one processor and one GPU. `--machine` puts yours in
their place and deletes the times of the old ones, so run `gpu` and `steps`, or `cpu`, in full before you
pass it. Leave it out on the machine that the file names.

`scripts/bench/apps.py report $OUT` compares every output with PyTorch's. Read it before `draw`, and
then read the sentences around the plots again, since they quote some of the numbers.
`git add -f home_page/assets/data/bench.json` adds the data file, whose folder has an ignored name.

A step at a time: `run.sh steps --cases gpt2,resnet50 --frameworks torchlean,torch`, or
`run.sh gpu --workloads heat,sort --sizes huge`.
