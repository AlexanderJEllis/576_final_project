# BindTrack experiment status

Snapshot: 2026-12-06. A shorter overview for the team is
[`progress_summary.md`](progress_summary.md); result tables are in
[`results/`](results/). Branch `main`. Everything under `runs/`,
`data/` and `logs/` is gitignored. This file is the record of what those
directories hold.

All metrics are on the test chromosomes (chr1, chr3, chr6), as medians over
experiments:

- **profile r (smooth)** is the per-base profile Pearson on peaks, with the
  observed profile Gaussian-smoothed (sigma 7). This is the convention in BPNet
  papers.
- **count r (peaks)** is the Pearson of predicted vs observed log total counts,
  on peaks only.
- **auPRC** separates peaks from negatives using predicted counts. It depends
  on the negatives, so it is not comparable between v1 and v2.

The negatives are GC-matched background plus other TFs' peaks. Protein
controls reuse the trained model and change only the protein given at test
time: `nearest` gives the most similar *other* training TF (cosine of
mean-pooled ESM-DBP embeddings), `shuffle` a random one.

Held-out TFs are split into two groups (`scripts/summarize_eval.py`):
**seen family** (a training TF shares a DBD family) and **new family** (no
training TF does). Only the second is genuine transfer.

## 1. Completed

### 1.1 v1: 49 experiments, 37 training TFs, 12 held-out TFs

| run | train profile r | train auPRC | held-out (seen family, 10) auPRC | held-out (new family, 2) auPRC |
|---|---|---|---|---|
| no protein (`k562_v1_none`) | 0.507 | 0.777 | 0.720 | 0.429 |
| FiLM after 3, 7 (`k562_v1_film`) | 0.623 | 0.909 | 0.812 | 0.467 |
| cross-attention after 1, 3, 5, 7 (`k562_v1_ca1357`) | 0.610 | 0.905 | 0.837 | 0.456 |
| cross-attention after 3, 7 (`k562_v1_crossattn`) | 0.600 | 0.899 | 0.837 | 0.442 |
| per-TF bpnet-lite (`k562_v1_bpnet`, trained on each TF itself) | 0.604 | 0.923 | | |

Other v1 sweep runs (`ca7`, `ca37_d256`, `ca37_f128`) were no better; see
`runs/v1_sweep_summary.tsv`. Full breakdown: `runs/v1_breakdown.tsv`.

### 1.2 v2 FiLM: 223 experiments, 166 training TFs, 57 held-out TFs

`k562_v2_film`, job 1104577: stopped early at epoch 54 (best epoch 44, about
9 h on one A4500).

| protein given | TF group | profile r (smooth) | count r (peaks) | auPRC |
|---|---|---|---|---|
| own | train (166) | 0.448 | 0.645 | 0.744 |
| own | held-out, seen family (43) | 0.350 | 0.569 | 0.732 |
| own | held-out, new family (14) | 0.329 | 0.552 | 0.532 |
| `nearest` | train | 0.340 | 0.553 | 0.660 |
| `shuffle` | train | 0.306 | 0.309 | 0.571 |

Paired differences, own protein minus `nearest`, median over TFs (auPRC):

| TF group | v1 FiLM | v2 FiLM | TFs where own protein wins (v2) |
|---|---|---|---|
| train | +0.099 | +0.049 | 93% |
| held-out, seen family | −0.001 | −0.003 | 47% |
| held-out, new family | −0.001 | +0.003 | 57% |

No protein (`k562_v2_none`, job 1104582, best epoch 25 of 36, validation
loss 785.0 vs FiLM 710.9). Paired per TF, FiLM minus no protein, median
(share of TFs where FiLM wins):

| TF group | auPRC | count r (peaks) | profile r (smooth) |
|---|---|---|---|
| train (166) | +0.085 (98%) | +0.159 (100%) | +0.080 (99%) |
| held-out, seen family (43) | +0.016 (70%) | +0.083 (77%) | +0.005 (51%) |
| held-out, new family (14) | +0.019 (57%) | +0.084 (93%) | +0.004 (57%) |

For held-out TFs the protein mostly sets binding strength (count r), not
location. Note that group medians are misleading here: the new-family median
auPRC is 0.589 without protein and 0.532 with FiLM, but paired per TF FiLM is
ahead. Use the paired numbers.

Quality strata (v2 FiLM, all TFs, auPRC): low read depth 0.770 (59) vs full
depth 0.703 (164); endogenous 0.801 (87) vs tagged 0.675 (136).

### 1.3 v2 fusion ablations (2026-12-06)

All on the standard v2 split, v2 negatives, up to 80 epochs (early stopping
10). Validation loss at the best epoch; test medians over the 166 training
TFs; "vs bpnet" is the median paired gap to the per-TF bpnet-lite models
(`runs/k562_v2_bpnet`, all 223 done). Held-out new family: own protein minus
`nearest` (auPRC), 14 TFs, paired Wilcoxon p. Full table:
`docs/results/v2_breakdown.tsv`.

| run | epochs (best) | valid loss | train auPRC | train count r | vs bpnet (auPRC) | new family vs nearest |
|---|---|---|---|---|---|---|
| `k562_v2_none` | 36 (25) | 785.0 | 0.644 | 0.475 | −0.096 | |
| `k562_v2_film` | 55 (44) | 710.9 | 0.744 | 0.645 | −0.012 | +0.003 (p 0.95) |
| `k562_v2_film_f128` | 62 (51) | 700.7 | 0.750 | 0.662 | −0.007 | −0.004 (p 0.76) |
| `k562_v2_film_dbd` | 78 (67) | 698.7 | 0.765 | 0.661 | −0.002 | +0.017 (p 0.10) |
| `k562_v2_ca1357` | 73 (72), 4-day limit | 705.1 | eval running | | | |
| `k562_v2_crossfilm1357` | 65 (63), 4-day limit | 689.7 | eval running | | | |
| `k562_v2_crossfilm357_p4` | 80 (79) | 687.3 | 0.775 | 0.699 | +0.010 | +0.004 (p 0.33) |
| `k562_v2_crossfilm357_p4_dbd` | 80 (76) | 687.2 | 0.772 | 0.697 | +0.009 | **+0.023 (p 0.04)** |
| `k562_v1_crossfilm1357` (v1) | 40 (39) | 574.4 (FiLM 579.9) | | | | |

Attention in the hybrid (`attention_spread.tsv`, median over TFs and heads):
mass on annotated DBD residues is 14–23% per block with full-length
proteins and 32–63% with DBD cropping (the rest is the ±20 flanks).

### 1.4 Reading so far

- **The protein branch is used.** Every protein-conditioned run beats the
  protein-agnostic one by about 0.1 auPRC, and a random protein removes most
  of the gain.
- **The hybrid is the best fusion**, and on training TFs it beats the 166
  per-TF bpnet-lite models (+0.010 auPRC, +0.008 count r). Query pooling by
  4 costs nothing.
- **With full-length proteins, held-out transfer is a nearest-neighbour
  lookup**: own protein vs `nearest` is about zero for every architecture.
- **DBD cropping gives the first positive gap over `nearest`** on
  new-family TFs (both DBD runs; p = 0.04 for the hybrid). Preliminary: 14
  TFs, one seed. The cross-validation in section 2 tests it properly.
- **Capacity:** the 128-filter trunk helps FiLM.
- **Read depth is not the problem.** The 59 low-depth experiments score
  higher, not lower. Tagged constructs score lower than endogenous antibodies.

## 2. Running and queued (submitted 2026-12-06)

GPU jobs run only on the A4500s (voltwn2, voltwn3, voltwn5;
`--constraint=A4500`). The Titans on voltml1 are too old for this torch build,
and the A40s on `largemem` fail with "CUDA unknown error".

**Memory.** The prepared training arrays are about 290 GB of uint16 (GPFS
compresses them to 5 GB) and are read at random through the page cache, which
counts against the job's memory limit. At 48 GB the cache thrashed: v2b FiLM
took 139 min per epoch (v2 FiLM, which happened to get 96 GB, took 7), and
`film_dbd` and `crossfilm357_p4` were slowed the same way. Training jobs now
ask for 76 GB (two fit on voltwn3 and voltwn5). The slow v2b FiLM run was
cancelled at epoch 23 (`runs/_cancelled_k562_v2b_film_48G`) and restarted.

**Priority.** All BindTrack sbatch scripts set `--nice=10000` or more, so the
jobs yield to the group's other GPU work. Preemption is off, so a job that has
started keeps its GPU until it ends. Job ids: `runs/cv/submitted_jobs.txt`.

| runs | configs | purpose |
|---|---|---|
| v2b FiLM | `k562_v2b_film` | restart with enough memory; FiLM on the fixed negatives |
| combined, seeds 0–2 | `k562_v2b_combined_s{0,1,2}` | hybrid after 3, 5, 7, queries pooled by 4, DBD only, 10% residue dropout, 128 filters, v2b negatives |
| CV combined, folds 0–4 | `cv/combined_f{0..4}` | generalization of the refined model |
| CV FiLM, folds 0–4 | `cv/film_f{0..4}` | the starting architecture on the same folds |
| CV no protein, folds 0–4 | `cv/none_f{0..4}` | protein-agnostic reference per fold |
| FiLM-DBD and hybrid-DBD, seeds 1–2 | `k562_v2_film_dbd_s*`, `k562_v2_crossfilm357_p4_dbd_s*` | replicate the DBD result on the standard split |
| per-TF bpnet-lite on v2b (array 0–3) | `runs/k562_v2b_bpnet` | upper bound for v2b auPRC |
| test evaluations of the two timed-out runs | `k562_v2_ca1357`, `k562_v2_crossfilm1357` | fill in section 1.3 |
| DBD-swap test | `scripts/swap_test.sbatch` | see below |

**Cross-validation design** (`scripts/make_cv_folds.py`, `metadata/cv/`).
Five folds over TFs on v2b data. Every TF is held out twice: once in the fold
that holds out its whole family group (families linked by multi-family TFs
go together, so no training TF shares any family: *novel*, 131 evaluations
over 39 groups), and once in another fold while relatives stay in training
(*seen*, 208 evaluations). C2H2 zinc fingers (90 TFs) get only seen folds,
reported separately: holding them all out would unbalance the folds, and
each zinc finger binds its own motif anyway. About 155 training TFs per fold.
`scripts/cv_stats.py` gives, per group and metric, the median with the own
protein and paired differences vs `nearest`, shuffle, FiLM, no protein and
per-TF bpnet-lite, with the share of TFs improved, Wilcoxon p and a 95%
bootstrap interval that resamples family groups (zinc fingers one by one).
Tried on the standard split, it gives hybrid-DBD vs `nearest` on new
families +0.023 auPRC, 95% interval 0.010–0.055.

**DBD-swap test** (`scripts/make_chimeras.py`, `metadata/chimeras/`,
`scripts/swap_test.py`). 30 pairs of training TFs from different families,
picked among the best-predicted (per-TF bpnet-lite auPRC ≥ 0.6, DBD span at
most half the protein). For each pair (A, B), A<-B is A with its
DNA-binding region (first to last annotated DBD residue) replaced by B's,
and B<-A the reverse; the 60 chimeras are embedded with ESM-DBP. Each model
predicts A's and B's test loci with A, B, A<-B and B<-A. `shift` = 1 means
the chimera binds like its DBD donor, 0 like the rest of its sequence. Run on
v2 FiLM, hybrid pooled, and their DBD-only versions; the combined model when
it finishes.

**New options** (all default off, so earlier configs are unchanged):

- `model.query_pool: k`: attention blocks attend once per window of k DNA
  positions and copy the result back. Attention cost drops k-fold; the
  residual stream stays at full resolution.
- `data.protein_region: dbd`: the protein bank keeps only the annotated
  DNA-binding-domain residues (`metadata/protein_dbd.tsv`) plus
  `dbd_flank` (20) on each side. Proteins without an annotated DBD (17 of 230)
  stay whole. For v2, 206 of 223 proteins are cropped, to a mean of 242
  residues (C2H2 zinc-finger proteins keep many fingers).
- `train.residue_dropout: p`: each residue is hidden with probability p in
  training, so no single residue can identify the protein.
- `scripts/make_negatives.py --stride`: strided candidate windows for GC
  matching (see 3.2).
- `data.split_file`: a TSV (name, split) that overrides the prepared index's
  train/held-out split; used by the cross-validation folds.

## 3. Still to run and decisions pending

1. When the CV runs finish: `.venv/bin/python scripts/cv_stats.py` (after
   collecting the v2b baselines with
   `scripts/reference_bpnet.py --config configs/k562_v2b.yaml --out-dir runs/k562_v2b_bpnet --collect`).
2. Mutated-DBD augmentation (re-embedding point-mutated sequences) was not
   run; DBD cropping and the swap test cover the same question more directly.
3. If the combined model does not beat the hybrid with pooled queries on v2b,
   attribute the difference with single-change runs (128 filters, DBD crop).

### 3.2 GC negatives (v2b)

The v2 negatives came from tangermeme's `extract_matching_loci`, which tiles
the genome into non-overlapping 2,114 bp windows. Matching 223,000 peaks at
once ran out of high-GC windows: every bin above GC 0.54 was short and was
filled from the 0.50–0.54 bins (KS 0.097; v1 was 0.009). v2b matches 600 peaks
per experiment (133,800) against windows every 529 bp that may overlap by up
to half a window. Each experiment uses only 20,000 of the shared regions, so
the smaller pool costs nothing. Result: 133,123 regions, KS 0.0076 on GC
values (0.0049 binned), with small shortfalls only above GC 0.68
(`logs/k562_v2b_neg-1105658.out`).

## 4. Data on hand

### 4.1 Tracked in git (`metadata/`)

| file | contents |
|---|---|
| `encode_selection.tsv` | v1: 49 experiments, hand-picked across 8 DNA-binding families, 37 train / 12 held-out |
| `proteins.{fa,tsv}`, `manifest.tsv` | v1 Swiss-Prot sequences and file manifest |
| `protein_dbd.tsv` | UniProt DNA-binding-domain ranges for all 230 proteins (`scripts/uniprot_dbd.py`); 17 have none annotated |
| `manifest_v2.tsv` | v2 file manifest |
| `encode_selection_v2.tsv` | v2: 223 experiments / 223 TFs, 166 train / 57 held-out; columns include `construct`, `n_peaks`, `warnings` |
| `proteins_v2.{fa,tsv}` | v2 sequences; columns include `protein_existence` and `match` (how each was resolved) |

**v2 ChIP-seq quality filters** (`scripts/encode_select.py --mode all`):

- **Audits:** no ERROR or NOT_COMPLIANT audit, and no "borderline replicate
  concordance" warning. "Low read depth" (under 20M usable fragments) is
  allowed: it would remove most of the ENCODE2-era K562 data (GATA1, REST,
  MYC, ...). It is recorded in the `warnings` column (59 experiments).
- **Replicates, control and peaks:** at least 2 biological replicates, a
  control with filtered BAMs, and at least 2,000 IDR thresholded peaks on
  chr1–22/X. Peak counts range from 2,079 to 76,142, median 10,267.
- **Target:** must be a TF in humantfs (Lambert 2018), matched by Entrez ID.
- **Construct:** endogenous antibody (87) or tagged construct (136). The tag
  leaves the TF sequence unchanged, so the canonical sequence is used.
- **One experiment per TF**, in this order of preference: the v1 experiment
  if it still passes (36 kept), then endogenous over tagged, then full depth
  over low depth, then most peaks.
- **v1 TFs that fail the filters and are absent from v2:** ESRRA, JUN, JUND,
  SPI1, SREBF1, TCF7, THRA.
- **v1 TFs with a different experiment in v2:** MAZ, REST, GATA2, LEF1,
  NR2F6, JUNB.
- **Splits:**
  - v1 TFs keep their v1 split.
  - New TFs in the Forkhead, IRF and RFX families are all held out.
  - About 20% of the remaining new TFs are held out, chosen by a hash of the
    gene name.
  - 8 held-out families have no training member.

**Protein quality** (`scripts/uniprot_fetch.py`):

- Reviewed Swiss-Prot canonical isoform only.
- Each TF is resolved both by Ensembl gene ID and by gene symbol, and the two
  must agree. That holds for 222 of 223; HOMEZ resolved by symbol only.
- Rejects fragments, protein existence weaker than transcript level,
  non-standard residues, and sequences under 50 residues. All 223 have
  evidence at the protein level.
- For CUX1 and DDIT3, which encode a second reviewed product (CASP and a uORF
  peptide), the entry named `<GENE>_HUMAN` is chosen.

### 4.2 On disk, gitignored (`data/`, about 65 GB)

| path | size | contents |
|---|---|---|
| `data/encode/reference/` | 1.8 GB | GRCh38 no-alt FASTA from NCBI (md5-checked) plus the IUPAC-masked copy, `.fai`, chrom sizes, ENCODE blacklist ENCFF356LFX |
| `data/encode/bigwig/` | 54 GB | stranded **read-count** bigWigs for all v1 and v2 experiments and controls |
| `data/encode/peaks/` | 83 MB | IDR thresholded narrowPeaks, including candidates rejected by the peak filter |
| `data/encode/gc_negatives.bed` | small | v1 GC-matched background (143,986 regions) |
| `data/encode/gc_negatives_v2.bed`, `_v2b.bed` | small | v2 background (222,986 regions, KS 0.097) and the re-matched v2b set |
| `data/prepared_k562_v2/`, `data/prepared_k562_v2b/` | 5.0 GB each on disk (about 290 GB uncompressed) | v2 and v2b per-experiment arrays |
| `data/genome_grch38/` | 816 MB | genome stored as uint8 codes (memmap), shared by all datasets |
| `data/prepared_k562_v1/` | 1.3 GB | v1 per-experiment loci, signal and control arrays (uint16 counts) |
| `data/embeddings/` | | ESM-DBP per-residue embeddings, fp16, 230 proteins (v1 + v2) |
| `data/esm_dbp/` | | ESM-DBP checkpoint |
| `runs/` | 49 MB | checkpoints, logs and evaluation tables |

**Signal is counts, not fold change.** Every track comes from ENCODE's
filtered, deduplicated GRCh38 BAMs (`output_type: alignments`). The BAMs are
md5-checked and converted with bpnet-lite's `bam2bw`, which counts read
5′ ends per strand. ENCODE's fold-change and p-value bigWigs are never
downloaded. `bindtrack.prepare` refuses non-integer signal when it stores
uint16. That fits the multinomial profile loss and the log-count loss.

Filesystem: /gpfs0 is 98% full, with 4.9 TB free. `.uv-cache/` (3.3 GB) can be
deleted.

## 5. How to check progress

```bash
squeue -u $USER
column -t runs/k562_v2_ca1357/log.tsv | cut -c1-200        # any run
ls runs/k562_v2_bpnet/*/eval.tsv | wc -l                   # baselines done (of 223)
.venv/bin/python scripts/summarize_eval.py runs/k562_v2_film runs/k562_v2_ca1357
```
