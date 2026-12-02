#!/bin/bash
# Attention-spread analysis (bindtrack.attention) for one or more finished runs.
#   sbatch scripts/attention.sbatch runs/k562_v1_crossattn runs/k562_v1_ca1357 ...
#SBATCH -J bt_attn
#SBATCH -p gpu
#SBATCH --nice=10000  # yield to the variant-caller (AdVeNtureFul) jobs, which take priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=A4500  # the Titan nodes (voltml1) are too old for this torch build
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export TMPDIR=$(mktemp -d /dev/shm/btattn.XXXXXX)
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} PYTHONUNBUFFERED=1
for run in "$@"; do
  echo "== $run"
  .venv/bin/python -m bindtrack.attention --run "$run"
done
