#!/bin/bash
# Download + convert ENCODE data. Submit the reference first, then the array:
#   ref=$(sbatch --parsable scripts/encode_download.sbatch reference)
#   n=$(.venv/bin/python scripts/encode_download.py metadata/encode_selection.tsv --list | awk '/n_tasks/{print $2-1}')
#   sbatch --dependency=afterok:$ref --array=0-$n%6 scripts/encode_download.sbatch
# %6 caps concurrent tasks, so at most ~6 tasks' BAMs (<90 GB) are on disk at once.
# Another selection: pass it first: sbatch --array=... scripts/encode_download.sbatch metadata/encode_selection_v2.tsv
#SBATCH -J encode_dl
#SBATCH -p commons,int
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SELECTION=metadata/encode_selection.tsv
case "${1:-}" in *.tsv) SELECTION=$1; shift;; esac
TASK=${1:-${SLURM_ARRAY_TASK_ID}}
.venv/bin/python scripts/encode_download.py "$SELECTION" --task "$TASK"
