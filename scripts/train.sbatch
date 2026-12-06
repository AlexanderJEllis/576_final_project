#!/bin/bash
# Train (and then evaluate) BindTrack on one GPU.
#   sbatch scripts/train.sbatch configs/example.yaml
#SBATCH -J bindtrack
#SBATCH -p gpu
#SBATCH --nice=10000  # yield to the variant-caller (AdVeNtureFul) jobs, which take priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=A4500  # Titans (voltml1): too old for this torch build; A40s (largemem): "CUDA unknown error"
#SBATCH -c 8
#SBATCH --mem=76G  # the training set (~290 GB uncompressed uint16) is read through the page cache; at 48G it thrashed (v2b FiLM 139 min/epoch vs 7 at 96G)
#SBATCH -t 4-00:00:00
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
# attention spread (only for runs with cross-attention blocks)
$PY -m bindtrack.attention --run "$RUN_DIR" || echo "no attention analysis for this run"
