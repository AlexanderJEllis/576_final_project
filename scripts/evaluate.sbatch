#!/bin/bash
# Re-run the test-set evaluations of a finished run (all protein controls).
#   sbatch scripts/evaluate.sbatch runs/k562_v1_crossattn
#SBATCH -J bt_eval
#SBATCH -p gpu
#SBATCH --nice=10000  # yield to the variant-caller (AdVeNtureFul) jobs, which take priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=A4500  # the Titan nodes (voltml1) are too old for this torch build
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
RUN_DIR=${1:?run dir}
cd "${SLURM_SUBMIT_DIR}"
export TMPDIR=$(mktemp -d /dev/shm/bteval.XXXXXX)
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} PYTHONUNBUFFERED=1
for c in none shuffle nearest; do
  .venv/bin/python -m bindtrack.evaluate --run "$RUN_DIR" --protein-control $c
done
