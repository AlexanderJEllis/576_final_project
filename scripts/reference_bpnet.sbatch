#!/bin/bash
# Per-TF bpnet-lite baselines: one model per experiment, several sharing a GPU.
#   sbatch --array=0-1 scripts/reference_bpnet.sbatch configs/k562_v1.yaml runs/k562_v1_bpnet
# Array task i of N takes every N-th experiment of the config's index; the
# small BPNets run PARALLEL at a time on the task's GPU. Afterwards:
#   .venv/bin/python scripts/reference_bpnet.py --config <cfg> --out-dir <dir> --collect
#SBATCH -J bpnet_ref
#SBATCH -p gpu
#SBATCH --nice=10000  # yield to the variant-caller (AdVeNtureFul) jobs, which take priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=A4500  # the Titan nodes (voltml1) are too old for this torch build
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%A_%a.out
set -euo pipefail
CONFIG=${1:?config}
OUT=${2:?out dir}
PARALLEL=${PARALLEL:-3}
cd "${SLURM_SUBMIT_DIR}"
export TMPDIR=$(mktemp -d /dev/shm/bpnetref.XXXXXX)
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=.venv/bin/python
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}
PREP=$($PY -c "from bindtrack.config import load_config; print(load_config('$CONFIG')['data']['prepared_dir'])")
mkdir -p "$OUT"
$PY -c "import json; e=sorted(json.load(open('$PREP/index.json'))['experiments']); print('\n'.join(e[$I::$N]))" |
  xargs -P "$PARALLEL" -I{} sh -c \
  "[ -s $OUT/{}/eval.tsv ] || $PY scripts/reference_bpnet.py --config $CONFIG --experiment {} --out-dir $OUT > $OUT/{}.log 2>&1 || echo FAILED {}"
