#!/bin/bash
# Train (and then evaluate) BindTrack on one GPU.
#   sbatch scripts/train.sbatch configs/example.yaml
#SBATCH -J bindtrack
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=A4500  # the Titan nodes (voltml1) are too old for this torch build
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
CONFIG=${1:?usage: sbatch scripts/train.sbatch <config.yaml>}
cd "${SLURM_SUBMIT_DIR}"
# DataLoader workers leave .nfs files that break temp cleanup on GPFS; use node-local /dev/shm.
export TMPDIR=$(mktemp -d /dev/shm/bindtrack.XXXXXX)
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONUNBUFFERED=1  # epoch lines reach the Slurm log as they happen
PY=.venv/bin/python

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.__version__, torch.version.cuda)"

$PY -m bindtrack.train --config "$CONFIG"

RUN_DIR=$($PY -c "from bindtrack.config import load_config; print(load_config('$CONFIG')['train']['run_dir'])")
$PY -m bindtrack.evaluate --run "$RUN_DIR"
$PY -m bindtrack.evaluate --run "$RUN_DIR" --protein-control shuffle
$PY -m bindtrack.evaluate --run "$RUN_DIR" --protein-control nearest
