#!/bin/bash
# Download ESM-DBP and embed every protein in metadata/proteins.fa.
#SBATCH -J embed
#SBATCH -p gpu
#SBATCH --gres=gpu:1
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
.venv/bin/python -m bindtrack.embed --fasta metadata/proteins.fa \
  --out-dir data/embeddings --checkpoint data/esm_dbp/ESM-DBP.model
