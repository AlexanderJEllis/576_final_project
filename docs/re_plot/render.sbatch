#!/bin/bash
#SBATCH --job-name=bindtrack-replot
#SBATCH --account=la72
#SBATCH --partition=commons
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=render-%j.log
set -euo pipefail

# Submit from this directory. Select an environment with requirements.txt installed:
# sbatch --export=ALL,REPLOT_PYTHON=/path/to/python render.sbatch
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/bindtrack-mpl-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
"${REPLOT_PYTHON:-python}" replot.py --outdir "${REPLOT_OUTDIR:-regenerated}"
