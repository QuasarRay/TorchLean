#!/usr/bin/env bash
# Time TorchLean at scale against the other frameworks, and draw the plots. README.md has the steps.
#
#   run.sh setup    make one Python environment per framework in $ENVS
#   run.sh data     download Cora and AG News for the steps `gcn`, `gat` and `charcnn`
#   run.sh build    build TorchLean for the GPU and for the CPU, both with LibTorch
#   run.sh check    five steps of GPT-2, ViT-B/16 and ResNet-50, and every program at its smallest size
#   run.sh gpu      the programs on the GPU, up to the size `huge`
#   run.sh steps    the training steps, the small ones and GPT-2, ViT-B/16 and ResNet-50
#   run.sh cpu      the programs on the CPU
#   run.sh draw     save the times of $OUT in the data file and draw every plot
#
# The machine is taken to be yours alone, so no case waits for it to be quiet (`--max-busy 100`).
# Give `check`, `gpu` and `steps` an idle GPU in CUDA_VISIBLE_DEVICES, and `cpu` eight idle cores in
# CORES. Arguments after the command go to apps.py or steps.py, for example `run.sh steps --cases gpt2`.
set -euo pipefail

root="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
ENVS=${ENVS:-$HOME/torchlean-bench}
OUT=${OUT:-$ENVS/out}
DATA=${DATA:-$ENVS/data}
CORES=${CORES:-0-7}

command=${1:?run.sh setup|data|build|check|gpu|steps|cpu|draw}
shift
python="$ENVS/torch/bin/python"

# The options of every run, with the frameworks that live outside the environment of PyTorch.
elsewhere=(--max-busy 100 --python "jax=$ENVS/jax/bin/python")
programs=("${elsewhere[@]}" --python "tensorflow=$ENVS/tensorflow/bin/python"
          --python "cupy=$ENVS/jax/bin/python" --python "numpy=$ENVS/jax/bin/python"
          --python "networkx=$ENVS/jax/bin/python")

# The executable of the build with the Lake option `$1`.
torchlean() {
  echo "$("$root/scripts/lake.sh" "-K$1=true" --torchlean-build-dir)/bin/torchlean"
}

export NVIDIA_TF32_OVERRIDE=0            # binary32 products in binary32, in every framework
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2

case "$command" in
  setup)
    for name in torch jax tensorflow; do python3 -m venv "$ENVS/$name"; done
    "$ENVS/torch/bin/pip" install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
    "$ENVS/torch/bin/pip" install numpy scipy pyarrow matplotlib==3.11.0
    "$ENVS/jax/bin/pip" install "jax[cuda13]==0.12.2" optax cupy-cuda13x==14.3.0 numpy scipy networkx==3.7
    "$ENVS/tensorflow/bin/pip" install "tensorflow[and-cuda]==2.22.1"
    ;;
  data)
    "$python" -I "$root/scripts/datasets/prepare_bench_data.py" --root "$DATA" fetch cora ag_news
    ;;
  build)
    "$root/scripts/lake.sh" -Kcuda=true build torchlean
    "$root/scripts/lake.sh" -Klibtorch=true build torchlean
    ;;
  check)
    "$python" "$root/scripts/bench/apps.py" run "$(torchlean cuda)" "$OUT/check" --phase gpu \
      --sizes small --reps 3 "${programs[@]}" "$@"
    "$python" "$root/scripts/bench/steps.py" run "$(torchlean cuda)" "$OUT/check" \
      --cases gpt2,vit-b16,resnet50 --warmup 3 --steps 5 "${elsewhere[@]}" "$@"
    ;;
  gpu)
    "$python" "$root/scripts/bench/apps.py" run "$(torchlean cuda)" "$OUT" --phase gpu --reps 15 \
      --warmup 5 --frameworks torchlean-replay,torch,torch-compile,jax,tensorflow,cupy \
      "${programs[@]}" "$@"
    ;;
  steps)
    "$python" "$root/scripts/bench/steps.py" run "$(torchlean cuda)" "$OUT" --rounds 3 \
      --data-dir "$DATA" "${elsewhere[@]}" "$@"
    ;;
  cpu)
    JAX_PLATFORMS=cpu "$python" "$root/scripts/bench/apps.py" run "$(torchlean libtorch)" "$OUT" \
      --phase cpu --reps 15 --cores "$CORES" --timeout 600 "${programs[@]}" "$@"
    ;;
  draw)
    commit=$(git -C "$root" rev-parse --short=8 HEAD)
    imports=()
    if compgen -G "$OUT/results-[cg]pu.jsonl" > /dev/null; then imports+=(--import-apps "$OUT" "$commit"); fi
    if [ -e "$OUT/results-steps.jsonl" ]; then imports+=(--import-steps "$OUT" "$commit"); fi
    "$python" "$root/scripts/figures.py" "${imports[@]}" "$@"
    ;;
  *)
    echo "run.sh: unknown command $command" >&2
    exit 2
    ;;
esac
