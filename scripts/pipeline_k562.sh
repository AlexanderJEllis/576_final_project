#!/bin/bash
# Submit the post-download K562 pipeline as dependent Slurm jobs:
#   manifest + GC-matched negatives + genome codes -> per-experiment prepare
#   (array) -> index -> train + evaluate on a GPU.
#
#   scripts/pipeline_k562.sh [dependency job id]     # e.g. the download array id
#   VERSION=v2 scripts/pipeline_k562.sh [dep]        # metadata/*_v2, configs/k562_v2.yaml
#
# Earlier steps (run once):
#   python scripts/encode_select.py --out metadata/encode_selection.tsv
#   python scripts/uniprot_fetch.py metadata/encode_selection.tsv metadata
#   sbatch scripts/embed.sbatch
#   (download array, see scripts/encode_download.sbatch)
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=${VERSION:-v1}
if [ "$VERSION" = v1 ]; then SFX=""; else SFX="_$VERSION"; fi
CONFIG=configs/k562_$VERSION.yaml
SELECTION=metadata/encode_selection$SFX.tsv
PROTEINS=metadata/proteins$SFX.tsv
MANIFEST=metadata/manifest$SFX.tsv
NEGATIVES=data/encode/gc_negatives$SFX.bed
PY=.venv/bin/python
DEP=${1:+--dependency=afterok:$1}
mkdir -p logs

N=$(($(tail -n +2 $SELECTION | wc -l) - 1))

setup=$(sbatch --parsable $DEP -J k562${SFX}_setup -p commons,int -c 8 --mem=64G -t 6:00:00 \
  -o logs/%x-%j.out --wrap "set -e
$PY scripts/make_manifest.py $SELECTION $PROTEINS $MANIFEST
[ -s $NEGATIVES ] || $PY scripts/make_negatives.py $MANIFEST data/encode/reference/GRCh38_no_alt.fa $NEGATIVES --per-experiment ${NEG_PER_EXPERIMENT:-3000}
$PY -m bindtrack.prepare --config $CONFIG --genome-only")

prep=$(sbatch --parsable --dependency=afterok:$setup -J k562${SFX}_prep -p commons,int \
  -c 4 --mem=32G -t 6:00:00 --array=0-$N%12 -o logs/%x-%A_%a.out \
  --wrap "$PY -m bindtrack.prepare --config $CONFIG --task \$SLURM_ARRAY_TASK_ID")

index=$(sbatch --parsable --dependency=afterok:$prep -J k562${SFX}_index -p commons,int \
  -c 1 --mem=4G -t 0:30:00 -o logs/%x-%j.out \
  --wrap "$PY -m bindtrack.prepare --config $CONFIG --index-only")

train=none
[ -n "${NO_TRAIN:-}" ] || train=$(sbatch --parsable --dependency=afterok:$index \
  -c 10 --mem=96G -t 3-00:00:00 scripts/train.sbatch $CONFIG)

echo "setup=$setup prep=$prep index=$index train=$train"
