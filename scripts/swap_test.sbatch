#!/bin/bash
# DBD-swap test (scripts/swap_test.py) for one or more finished runs.
#   sbatch scripts/swap_test.sbatch runs/k562_v2_film runs/k562_v2_crossfilm357_p4
# Needs the chimera embeddings: sbatch scripts/embed.sbatch metadata/chimeras/chimeras.fa
#SBATCH -J bt_swap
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
export TMPDIR=$(mktemp -d /dev/shm/btswap.XXXXXX)
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} PYTHONUNBUFFERED=1
for RUN in "$@"; do
  echo "== $RUN"
  .venv/bin/python scripts/swap_test.py --run "$RUN"
done
