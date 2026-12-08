# Training runs

One directory per trained model, named after its config in
[`../configs/`](../configs). Three naming families:

| prefix | what it is |
|---|---|
| `k562_v1_*` | the first 49-TF selection, 37 train / 12 held out |
| `k562_v2_*` | 223 K562 experiments, 166 train / 57 held out |
| `k562_v2b_*` | v2 with GC-matched negatives (see `scripts/make_negatives.py`) |
| `cv/*_f0`…`_f4` | the five cross-validation folds, split by DBD family |

A trailing `_dbd` means the protein input was cropped to the DNA-binding
domain ±20 residues; `_s0`, `_s1`, `_s2` are seed replicates.

## Files inside a run directory

| file | what it holds |
|---|---|
| `best.pt` | **the model.** Checkpoint at the lowest validation loss — this is the one to load |
| `final.pt` | the last epoch's weights. Not tracked in git: usually worse than `best.pt`, and only useful for resuming |
| `config.yaml` | the exact config this run was trained with, after defaults were filled in |
| `log.tsv` | one row per epoch (see below) |
| `meta.json` | the protein list in model order, `protein_dim`, `count_loss_weight`, `use_controls` — what `best.pt` needs to be interpreted |
| `eval_none.tsv` | test-set metrics per experiment, each TF given its own protein |
| `eval_nearest.tsv` | the same, each TF given its most similar *training* TF's protein |
| `eval_shuffle.tsv` | the same, each TF given a random TF's protein |
| `nearest_proteins.tsv` | which training TF was substituted for which, and the embedding cosine between them |
| `attention_spread.tsv` | per experiment, block and head: where cross-attention put its mass, including the share on DBD residues. Only for runs with attention blocks |
| `swap_test.tsv` | DBD-swap chimeras: how far the prediction moved toward the TF that donated the domain. Only where `scripts/swap_test.py` was run |

### `best.pt`

A dict with three keys, saved by `bindtrack/train.py`:

```python
import torch
ckpt = torch.load("runs/k562_v2_crossfilm357_p4/best.pt", map_location="cpu")
ckpt["model"]    # state_dict
ckpt["config"]   # the run's config
ckpt["meta"]     # proteins, protein_dim, count_loss_weight, use_controls
```

`meta["proteins"]` is the UniProt accession per protein index, in the order
the model's protein bank expects. A model is only meaningful together with
the embeddings in `data/embeddings/` that those accessions name.

### `log.tsv`

`epoch`, `step`, `train_time`, `valid_time`, `lr`, `train_profile_loss`,
`train_count_loss`, `valid_loss`, `valid_profile_loss`, `valid_count_loss`,
`valid_profile_pearson`, `valid_profile_jsd`, `valid_count_pearson`,
`valid_peak_auprc`, `saved`.

`saved` marks the epochs where validation loss improved; the last such epoch
is what `best.pt` holds. Times are seconds. Comparing `train_time` across
runs is how the page-cache problem was found (25 min/epoch on a node with
room, 50 on one without).

### The eval tables

All three have the same columns: `experiment`, `tf`, `family`, `tf_split`,
`n`, `n_peaks`, then the metrics — `profile_pearson`,
`profile_pearson_smooth`, `profile_jsd`, `count_pearson`,
`count_pearson_peaks`, `count_spearman`, `peak_auprc`.

Metrics are on the test chromosomes (chr1, chr3, chr6). `tf_split` says
whether that TF was trained on. Because the three tables are the same TFs on
the same loci, differences between them are paired per TF, which is why the
statistics are Wilcoxon signed-rank rather than t-tests.

## Files at this level

| file | what it holds |
|---|---|
| `v1_sweep_summary.tsv`, `v1_breakdown.tsv` | the v1 fusion sweep, summarised by `scripts/summarize_eval.py` |
| `v2_breakdown.tsv` | the v2 ablation by TF group and quality stratum (a copy lives in `docs/results/`) |
| `cv/cv_stats.tsv` | per architecture, group and metric: own protein vs the controls, with win share, Wilcoxon p and bootstrap intervals |
| `cv/cv_per_tf.tsv` | every held-out cross-validation evaluation, one row per TF per fold |

## What is not tracked

`final.pt`, the three per-TF `*_bpnet/` reference trees (hundreds of small
single-TF baseline models, about 360 MB), and `_cancelled_*` runs. See
[`../.gitignore`](../.gitignore).

The bpnet reference trees are rebuilt with
`scripts/reference_bpnet.py --config <config> --out-dir <dir>`.

## Caveat on epoch budgets

Most runs stopped on a budget, not on convergence. `k562_v2_crossfilm357_p4`,
the model most results are quoted from, had its best epoch at 79 of a cap of
80. `k562_v2_ca1357` and `k562_v2_crossfilm1357` were still improving when
Slurm ended them at the four-day wall, so their numbers are lower bounds.
`log.tsv` shows this per run: compare the last `saved` epoch with the last
row.
