#!/bin/bash
# Download ESM-DBP and embed every protein in metadata/proteins.fa (or the FASTA given
# as the first argument;
# proteins that already have an embedding are skipped).
#SBATCH -J embed
#SBATCH -p gpu
#SBATCH --nice=10000  # yield to the variant-caller (AdVeNtureFul) jobs, which take priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=A4500  # the Titan nodes (voltml1) are too old for this torch build
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p data/esm_dbp
if [ ! -s data/esm_dbp/ESM-DBP.model ]; then
  curl -sSfL --retry 5 -o data/esm_dbp/ESM-DBP.model.part \
    https://huggingface.co/zengwenwu/ESM-DBP/resolve/main/ESM-DBP.model
  mv data/esm_dbp/ESM-DBP.model.part data/esm_dbp/ESM-DBP.model
fi
.venv/bin/python -m bindtrack.embed --fasta "${1:-metadata/proteins.fa}" \
  --out-dir data/embeddings --checkpoint data/esm_dbp/ESM-DBP.model
