# Redrawn Results figures

The three Results figures have matching typography, short titles and labels,
and a consistent blue/orange palette. P-values, sample counts, and numeric
effect-size annotations have been removed from the artwork. The saved
evaluation results are unchanged; this package performs no training or inference.
Original figures and report files are preserved.

| Figure | PNG preview | Vector files |
| --- | --- | --- |
| Shared vs. individual models | [PNG](fig3_shared_vs_individual.png) | [PDF](fig3_shared_vs_individual.pdf), [SVG](fig3_shared_vs_individual.svg) |
| Protein substitution | [PNG](fig4_protein_substitution.png) | [PDF](fig4_protein_substitution.pdf), [SVG](fig4_protein_substitution.svg) |
| Domain swaps | [PNG](fig5_domain_swap.png) | [PDF](fig5_domain_swap.pdf), [SVG](fig5_domain_swap.svg) |

The figure numbers follow their order in `final_report_writeup.md`, rather
than the original plotting script's filenames. All three have the same page
size (6.3 × 5.2 inches). PNG files are 300 dpi; PDF and SVG retain vector text
and drawing elements.

## Reproduce

Use Python 3.11 with the packages in `requirements.txt`. From this directory:

```bash
python -m pip install -r requirements.txt
MPLCONFIGDIR=/tmp/bindtrack-mpl python replot.py --outdir regenerated
```

Only NumPy and Matplotlib are needed. The input snapshots travel with the
script, so no original dataset, checkpoint, or repository checkout is required.
Use the cluster's compute-job workflow when running on the shared cluster;
`render.sbatch` provides the command used here.

By default the script refuses to replace existing output files. Use a fresh
output directory, or explicitly add `--overwrite` to replace rendered outputs.
An input-hash check and numerical consistency checks run before/during plotting.
`plot_metadata.json` records the versions, filtering, and validated counts.

## What the labels mean

**Shared vs. individual models.** Each point is one protein, evaluated on
held-out chromosomes. The x-axis is the separate BPNet model's peak-detection
score; the y-axis is BindTrack's score. Both axes use the same auPRC scale.
Above the dashed equal-score line favors BindTrack. All 166 original points
are retained. These are proteins available during training, tested on new
chromosomes; this figure does not measure transfer to new proteins.

**Protein substitution.** Each dot is the median difference between using
the correct protein and substituting the most similar protein available during
training. A positive value means the substitution reduced the score. Horizontal
lines are the original 95% confidence intervals, obtained by resampling whole
protein-family groups. They are asymmetric, and the interval crossing zero is
preserved. Both groups contain test proteins excluded from training. “Unseen
family” means no family member was in training; “Seen family” means a family
member was available. This compares sensitivity to substitution, not the two
groups' absolute performance. Peak detection uses auPRC; count and profile
use correlation, measuring signal strength and signal shape respectively.
The source results include two of five planned cross-validation folds.

**Domain swaps.** FiLM and Hybrid are two BindTrack model versions. Blue circles
use the full protein; orange diamonds use the DNA-binding region and its short
flanks (20 amino acids on either side, where available). Each dot is a swap
direction. The short dark tick is the median of that row. Zero corresponds to
the original protein's behavior; one corresponds to the protein donating the
binding region. Values outside zero to one are valid normalized shifts and are
retained. The original `abs(gap) >= 0.1` filter is preserved: a pair is included
only when that model distinguishes the two original proteins sufficiently.
The retained pair set therefore differs across model versions.

Colors have separate meanings in the two figures: family familiarity in the
substitution plot, and protein input in the swap plot. Marker shapes duplicate
the color coding in both legends.

## Data and provenance

`data/` contains unchanged copies of the source evaluation tables. The
original paths, repository revision, and SHA-256 hashes are recorded in
`source_manifest.json`. `plotted_data/` contains the exact values used by each
redrawn figure, including individual retained swap directions. No points are
clipped or discarded for appearance. The script checks the substitution
medians against the per-protein table, and the swap counts and medians against
the original summary.

Original sources:

- `docs/figures/fig4_vs_bpnet.tsv`
- `docs/figures/fig2_generalization.tsv` and `runs/cv/cv_per_tf.tsv`
- `docs/figures/fig3_swap.tsv` and the four matching `runs/*/swap_test.tsv` files
