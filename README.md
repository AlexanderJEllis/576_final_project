# 576_final_project
Final project repository for 576, 2026 spring, with a group of Alexander Ellis, Yanapat Jathana, and Precious Castillo.

## BindTrack

BindTrack predicts base-resolution, stranded ChIP-seq profiles and total counts
from a DNA window and a TF's protein sequence. It is a BPNet whose DNA trunk is
conditioned on per-residue ESM-DBP embeddings through cross-attention.

The BPNet layers, losses, metrics, logger and signal extraction all come from
[bpnet-lite](https://github.com/jmschrei/bpnet-lite) and tangermeme; nothing is
reimplemented. The only copied code is the 20-line `BPNet.forward` with fusion
calls added (`bindtrack/model.py`). The tests check it against bpnet-lite.

```
DNA (4 x 2114) ─ BPNet iconv + dilated residual convs ─┐
                                                       ├─ cross-attention (DNA queries,
protein ─ ESM-DBP (T x 1280), precomputed ─────────────┘   residue keys/values), gated
                                                       │
                       BPNet profile head (+controls) ─┴─ BPNet count head (+controls)
                       -> (2 x 1000) logits               -> log total count
loss = MNLL(profile, peaks only) + w * MSE(log1p counts)   (bpnetlite.losses._mixture_loss)
```

Each fusion block's gate starts at zero, so an untrained BindTrack is exactly a
BPNet. That makes it possible to warm-start the trunk from a trained bpnet-lite
model (`model.warm_start_bpnet`). `fusion: none` is the protein-agnostic
ablation, and `fusion: film` is a pooled-protein baseline.

### Layout

| file | purpose |
|---|---|
| `bindtrack/model.py` | `BindTrack`, `CrossAttentionFusion`, `FiLMFusion`, `ProteinBank` |
| `bindtrack/embed.py` | ESM-DBP / ESM2 per-residue embeddings, one `.pt` per protein |
| `bindtrack/prepare.py` | manifest -> per-experiment loci + signal/control arrays (via `tangermeme.io.extract_loci`) |
| `bindtrack/genome.py` | shared memory-mapped genome; one-hot windows built on the fly |
| `bindtrack/data.py` | `MultiTFDataset` (jitter/RC like bpnet-lite), `PeakNegativeSampler` |
| `bindtrack/engine.py` | forward/loss/streaming evaluation (bpnet-lite losses and metrics) |
| `bindtrack/train.py` | training loop (bpnet-lite `fit` defaults) |
| `bindtrack/evaluate.py` | per-experiment test metrics, train vs held-out TFs, protein-shuffle control |
| `scripts/make_toy_data.py` | synthetic 4-TF dataset for smoke tests |
| `scripts/train.sbatch` | train + evaluate on one GPU (`gpu` partition) |
| `scripts/reference_bpnet.py` | plain bpnet-lite BPNet on one experiment (per-TF baseline / cross-check) |
| `bindtrack/attention.py` | attention spread per block/head: entropy, per-position variation, mass on the DNA-binding domain |
| `scripts/summarize_eval.py` | test results by TF group (train / held-out seen family / held-out new family) and quality flags, vs `nearest`, `shuffle` and per-TF bpnet-lite |
| `scripts/make_cv_folds.py` | cross-validation folds over TFs: every TF held out once with its whole family (novel) and once with relatives in training (seen) |
| `scripts/cv_stats.py` | generalization statistics from the CV runs: paired tests vs `nearest`, shuffle, other architectures and per-TF bpnet-lite, with family-level bootstrap intervals |
| `scripts/make_chimeras.py`, `scripts/swap_test.py` | DBD-swap chimeras and the test of whether predictions follow the swapped DNA-binding domain |
| `scripts/plot_figures.py` | poster figures into `docs/figures/` (PNG + PDF, each with the plotted numbers as a TSV); see `docs/figures/README.md` for captions |

### Setup

```bash
export UV_CACHE_DIR=$PWD/.uv-cache UV_PYTHON_INSTALL_DIR=$PWD/.uv-python
uv venv --python-preference only-managed --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

(The uv-managed Python is needed because the system Python 3.11 lacks headers
for building `macs3`, a bpnet-lite dependency.)

### Smoke test (a few minutes on CPU)

```bash
.venv/bin/python scripts/make_toy_data.py data/toy     # also writes configs/toy.yaml
.venv/bin/python -m bindtrack.prepare --config configs/toy.yaml
.venv/bin/python -m pytest -q tests
.venv/bin/python -m bindtrack.train --config configs/toy.yaml
```

For a run long enough to check that the model learns, generate
`scripts/make_toy_data.py data/toy_big 8` and train on a GPU node. Results on
an A4500 (30 epochs, test chromosome, median over experiments):

| | profile Pearson | count Pearson | peak auPRC |
|---|---|---|---|
| train TFs | 0.68 | 0.83 | 0.98 |
| held-out paralog (TF_D) | 0.58 | 0.82 | 0.97 |
| train TFs, protein shuffled | 0.42 | 0.34 | 0.64 |

Trained on TF_A alone, BindTrack matched the bpnet-lite reference: validation
profile Pearson 0.65 vs 0.66.

### Real data: ENCODE K562 (configs/k562_v1.yaml)

There are 49 TF ChIP-seq experiments in K562, one per TF, across 8 DBD families
(bZIP, bHLH, Ets, C2H2 ZF, nuclear receptor, GATA, HMG/Sox, RFX). 12 TFs are
held out: one or two paralogs per family, plus the whole RFX family. All are
antibody experiments against the endogenous protein that pass ENCODE audits
(no ERROR or NOT_COMPLIANT).

| step | command | output |
|---|---|---|
| 1. select experiments + resolve files (ENCODE API) | `scripts/encode_select.py` | `metadata/encode_selection.tsv` |
| 2. canonical Swiss-Prot sequences | `scripts/uniprot_fetch.py` | `metadata/proteins.{fa,tsv}` |
| 3. ESM-DBP embeddings (GPU) | `sbatch scripts/embed.sbatch` | `data/embeddings/<UniProt>.pt` |
| 4. reference, peaks, BAMs -> stranded 5' count bigWigs | `scripts/encode_download.sbatch` (array) | `data/encode/{reference,peaks,bigwig}/` |
| 5. manifest, GC-matched negatives, prepare, train | `scripts/pipeline_k562.sh` | `metadata/manifest.tsv`, `data/prepared_k562_v1/`, `runs/k562_v1_crossattn/` |

Step 1 needs the humantfs table (Lambert et al. 2018) saved as
`data/encode/humantfs_v1.01.csv`; it is used to keep only real TFs and to label
DBD families. In step 4 the BAMs (about 310 GB in total) are md5-checked,
converted with bpnet-lite's `bam2bw`, and deleted. With 6 concurrent tasks, at
most about 90 GB of BAMs are on disk at any time. Everything under `data/` is
gitignored and can be rebuilt with these scripts; `metadata/` is tracked.

Run all of this as Slurm jobs, not on the head nodes.

**Progress so far:** start with [docs/progress_summary.md](docs/progress_summary.md)
(one-page overview of results and what they mean). The full record of runs,
running jobs, next steps and data is in
[docs/experiment_status.md](docs/experiment_status.md); per-TF result tables
are in [docs/results/](docs/results/).

### Design notes

- **Negatives.** Each experiment's negatives include GC-matched background
  *and other TFs' peaks*, both scored against this experiment's own signal.
  Without the other-TF peaks the model can learn "regulatory-looking DNA" and
  ignore the protein. The profile loss uses peaks only, as in bpnet-lite.
- **Splits.** Splits are by chromosome (train/valid/test) *and* by TF
  (`split`). Training uses train-TFs on training chromosomes; evaluation reports
  train-TFs and held-out TFs on the test chromosomes.
- **Checks to report.** The `--protein-control shuffle` evaluation should be
  clearly worse than the normal one. If it isn't, the protein branch is unused.
  Also compare against `fusion: none` and against a per-TF bpnet-lite model.
