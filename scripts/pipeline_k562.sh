#!/bin/bash
# Submit the post-download K562 pipeline as dependent Slurm jobs:
#   manifest + GC-matched negatives + genome codes -> per-experiment prepare
#   (array) -> index -> train + evaluate on a GPU.
#
#   scripts/pipeline_k562.sh [dependency job id]     # e.g. the download array id
#
# Earlier steps (run once):
#   python scripts/encode_select.py --out metadata/encode_selection.tsv
#   python scripts/uniprot_fetch.py metadata/encode_selection.tsv metadata
#   sbatch scripts/embed.sbatch
#   (download array, see scripts/encode_download.sbatch)
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=configs/k562_v1.yaml
PY=.venv/bin/python
DEP=${1:+--dependency=afterok:$1}
mkdir -p logs

N=$(($(tail -n +2 metadata/encode_selection.tsv | wc -l) - 1))

setup=$(sbatch --parsable $DEP -J k562_setup -p commons,int -c 8 --mem=64G -t 6:00:00 \
  -o logs/%x-%j.out --wrap "set -e
$PY scripts/make_manifest.py metadata/encode_selection.tsv metadata/proteins.tsv metadata/manifest.tsv
$PY scripts/make_negatives.py metadata/manifest.tsv data/encode/reference/GRCh38_no_alt.fa data/encode/gc_negatives.bed
$PY -m bindtrack.prepare --config $CONFIG --genome-only")

prep=$(sbatch --parsable --dependency=afterok:$setup -J k562_prep -p commons,int \
  -c 4 --mem=32G -t 6:00:00 --array=0-$N%12 -o logs/%x-%A_%a.out \
  --wrap "$PY -m bindtrack.prepare --config $CONFIG --task \$SLURM_ARRAY_TASK_ID")

index=$(sbatch --parsable --dependency=afterok:$prep -J k562_index -p commons,int \
  -c 1 --mem=4G -t 0:30:00 -o logs/%x-%j.out \
  --wrap "$PY -m bindtrack.prepare --config $CONFIG --index-only")

train=$(sbatch --parsable --dependency=afterok:$index -c 10 --mem=96G -t 3-00:00:00 \
  scripts/train.sbatch $CONFIG)

echo "setup=$setup prep=$prep index=$index train=$train"
