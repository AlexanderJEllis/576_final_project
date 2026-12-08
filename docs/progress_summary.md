# BindTrack: progress summary

As of 2026-12-08. This is the short version for the team. The full record
(every run, job, data filter and file) is in
[`experiment_status.md`](experiment_status.md). Per-TF result tables are in
[`results/`](results/). Figures are in [`figures/`](figures/) (PNG + PDF, each
with the plotted numbers beside it); the poster-ready copies and a placement
guide are in [`poster/`](poster/). The interactive explainer of the fusion
blocks is [`fusion_explainer.html`](fusion_explainer.html) (open it in a
browser).

## 1. What we are building

**Question.** Can one model predict a TF's ChIP-seq signal from DNA plus the
TF's protein sequence, including for TFs it never saw in training?

**Model.** A BPNet DNA trunk from bpnet-lite: 8 dilated convolution layers,
2,114 bp in, 1,000 bp stranded profile plus total count out. It is conditioned
on per-residue ESM-DBP protein embeddings through fusion blocks inserted
between the convolution layers:

| fusion | what the DNA sees of the protein |
|---|---|
| `none` | nothing (protein-agnostic ablation) |
| `film` | one pooled protein vector that scales and shifts every channel |
| `crossattn` | each DNA position attends over the residues (gated, starts at zero) |
| `crossfilm` (hybrid) | attention produces a per-position scale and shift |

**Evaluation.** Test chromosomes are chr1, chr3 and chr6. Held-out TFs are
split into two groups:

- **seen family:** a training TF shares the DNA-binding-domain family;
- **new family:** no training TF does. This is the real transfer test.

Two protein controls check what the model uses at test time:

- `nearest`: the most similar *other* training TF's protein;
- `shuffle`: a random TF's protein.

If a held-out TF's own protein does no better than `nearest`, the model is
doing a nearest-neighbour lookup, not reading the sequence.

## 2. Data

| set | experiments / TFs | train / held-out TFs | notes |
|---|---|---|---|
| v1 | 49 / 49 | 37 / 12 | hand-picked across 8 DBD families |
| v2 | 223 / 223 | 166 / 57 | every K562 ENCODE TF ChIP-seq passing quality filters (audits, 2 replicates, ≥ 2,000 IDR peaks, humantfs TF) |
| v2b | same as v2 | same | v2 with better GC-matched negatives (see 4) |

Signal is read counts from ENCODE's filtered BAMs, not fold change. Proteins
are reviewed Swiss-Prot canonical sequences. All 223 v2 proteins have
protein-level evidence.

## 3. Results so far

All numbers are medians over TFs on the test chromosomes.

### 3.1 v1 (49 TFs)

| model | train auPRC | train profile r | held-out seen family auPRC | held-out new family auPRC |
|---|---|---|---|---|
| no protein | 0.777 | 0.507 | 0.720 | 0.429 |
| FiLM | **0.909** | **0.623** | 0.812 | 0.467 |
| cross-attention, 4 blocks | 0.905 | 0.610 | **0.837** | 0.456 |
| per-TF bpnet-lite (37 separate models) | 0.923 | 0.604 | | |

### 3.2 v2 (223 TFs): architecture refinement

auPRC is not comparable between v1 and v2, because the negatives differ.
Validation loss is on the validation chromosomes (lower is better); the
other columns are test-chromosome medians over the 166 training TFs. The
last column is the median paired gap to a bpnet-lite model trained on each
TF alone.

| model | valid loss | auPRC | count r (peaks) | auPRC vs per-TF bpnet-lite |
|---|---|---|---|---|
| no protein | 785.0 | 0.644 | 0.475 | −0.096 |
| FiLM (start) | 710.9 | 0.744 | 0.645 | −0.012 |
| FiLM, 128 filters | 700.7 | 0.750 | 0.662 | −0.007 |
| FiLM, DBD only | 698.7 | 0.765 | 0.661 | −0.002 |
| cross-attention, 4 blocks | 705.1 | 0.755 | 0.662 | −0.004 |
| hybrid, 4 blocks | 689.7 | 0.769 | 0.697 | +0.005 |
| **hybrid, 3 blocks, queries pooled by 4** | **687.3** | **0.775** | **0.699** | **+0.010** |
| hybrid pooled, DBD only | 687.2 | 0.772 | 0.697 | +0.009 |

The hybrid ("crossfilm": attention over residues turned into a per-position
FiLM scale and shift) is the best architecture. With it, one model matches
or beats 166 per-TF models on their own TFs. Pooling attention queries by 4
costs nothing. v1 shows the same order (valid loss: hybrid 574.4, FiLM
579.9, cross-attention 584.8). Figure:
[`figures/fig1_architecture.pdf`](figures/fig1_architecture.pdf).

The last column is the median *paired* difference, which is the comparison
that matches the experiment: every TF is scored twice on identical loci. It
is not the difference of the two medians (+0.003 for the hybrid), and the
paired one is the number to quote. Per TF the hybrid beats its private
bpnet-lite on 119 of 166 TFs (p = 8e-09); the win comes from rescuing TFs
whose own model is weak rather than from beating strong ones
([`figures/fig4_vs_bpnet.pdf`](figures/fig4_vs_bpnet.pdf)).

### 3.3 Does the model read new proteins?

Own protein minus `nearest` (the most similar training TF's protein), on
held-out TFs from families with no training member (14 TFs). Paired
Wilcoxon p-values.

| model | auPRC | count r (peaks) |
|---|---|---|
| FiLM (full protein) | +0.003 (p = 0.95) | −0.011 |
| FiLM, 128 filters | −0.004 | +0.002 |
| hybrid pooled (full protein) | +0.004 (p = 0.33) | +0.002 |
| FiLM, DBD only | +0.017 (p = 0.10), 71% of TFs | +0.021 (p = 0.10) |
| **hybrid pooled, DBD only** | **+0.023 (p = 0.04)**, 64% | **+0.022 (p = 0.03)** |

Against the no-protein model, every conditioned model helps held-out TFs,
mostly in binding strength (count r +0.08 to +0.13, p < 0.001) and less in
peak calling (auPRC +0.02 to +0.03).

### 3.3a Cross-validation (2 of 5 folds)

The 14-TF result above was one split and one seed. The cross-validation
re-asks it with folds that partition the TF set, so no TF is counted twice.
Folds 0 and 1 of the combined model are in: 54 held-out TFs with no relative
in training, 46 with one. Own protein minus `nearest`, 95% bootstrap
intervals resampling family groups
([`figures/fig2_generalization.pdf`](figures/fig2_generalization.pdf)):

| | no relative in training (n = 54) | relative in training (n = 46) |
|---|---|---|
| peak auPRC | **+0.028** (CI 0.010–0.033), p < 0.001 | +0.003, **p = 0.93** |
| count r (peaks) | **+0.092** (CI 0.053–0.113), p < 0.001 | +0.032, p < 0.001 |
| profile r | **+0.052** (CI 0.043–0.073), p < 0.001 | +0.028, p = 0.004 |

The marginal p = 0.04 on 14 TFs is now p < 0.001 on 54, with an interval
clear of zero. The contrast between the columns is the result: when a
relative is in training, substituting the look-alike's protein costs nothing;
when there is none, the model has to read the sequence. Folds 2–4 are still
training.

### 3.3b DBD-swap chimeras

The causal counterpart. 30 pairs; each chimera is TF A's protein carrying TF
B's DNA-binding region. A shift of 1 means the prediction behaves like the TF
that donated the DBD, 0 means the swap is ignored. Pairs the model cannot
tell apart (|gap| < 0.1 auPRC) are excluded
([`figures/fig3_swap.pdf`](figures/fig3_swap.pdf)):

| model | median shift | p vs 0 |
|---|---|---|
| FiLM, full-length | 0.26 | 5e-08 |
| hybrid pooled, full-length | 0.32 | 6e-10 |
| hybrid pooled, DBD only | 0.68 | 4e-10 |
| FiLM, DBD only | **0.81** | 3e-14 |

The models that attend to the DBD are the ones that follow it when it moves.
Attention mass on DBD residues rises from 0.22 (full-length) to 0.41
(cropped) — [`figures/fig5_attention.pdf`](figures/fig5_attention.pdf).

### 3.4 What this means

1. **The protein input is used.** Conditioned models beat the no-protein
   model by about 0.1 auPRC on training TFs. A random protein removes most of
   that gain.
2. **One model now beats many per-TF models on training TFs** (hybrid pooled:
   +0.010 auPRC, +0.008 count r over 166 separate bpnet-lite models).
3. **With full-length proteins, transfer is a nearest-neighbour lookup.** A
   held-out TF's own protein does no better than its closest training
   relative's, for FiLM, cross-attention and the hybrid alike.
4. **Cropping to the DNA-binding domain is what turns lookup into reading.**
   On the single split it was +0.02 over `nearest` at p ≈ 0.04 on 14 TFs; the
   first two cross-validation folds put it at +0.028 on 54 TFs at p < 0.001,
   and the chimera test shows the cropped models following a transplanted DBD
   where the full-length models do not. Cropping costs −0.001 to −0.004 auPRC
   on TFs the model already knows, which is the right trade.
5. **Capacity matters.** The 128-filter trunk helps FiLM (valid loss 710.9
   to 700.7); on the 36 TFs shared with v1, v2 FiLM's profile r was lower
   (0.571 vs 0.623).
6. **Data quality strata.** Low-read-depth experiments score higher, not
   lower. Tagged constructs score lower than endogenous antibodies (auPRC
   0.675 vs 0.801).

## 4. Fixes and changes made along the way

**GC-matched negatives.** v2's negatives were poorly GC-matched (KS 0.097),
because tangermeme's non-overlapping tiling runs out of high-GC windows when
matching 223k peaks. `scripts/make_negatives.py --stride 529` uses
overlapping candidate windows, which brings KS down to 0.0076. Those
negatives are the v2b dataset.

**New model options** (all off by default):

- `model.fusion: crossfilm` (hybrid) and `model.query_pool`: attention once
  per k DNA positions.
- `data.protein_region: dbd`: keep only DBD residues ±20.
- `train.residue_dropout`: randomly hide residues during training.
- `data.split_file`: override the train/held-out split (cross-validation).

**Compute.** The training data are about 290 GB of uint16 arrays (5 GB on
disk thanks to GPFS compression), read at random through the page cache.
Jobs capped at 48 GB thrashed (2.3 h per epoch instead of 7 min), so training
now asks for 76 GB. Only the A4500 GPUs work with our torch build: the Titans
are too old, and the A40s fail with "CUDA unknown error".

## 5. The 2026-12-06 iteration: what has landed

Goal was a refined architecture, better results, and statistics on
generalization that do not rest on 14 TFs.

**Done.** The two runs that hit the 4-day wall were evaluated, completing the
ablation table above. The DBD-swap test ran (3.3b). Cross-validation folds 0
and 1 of the combined model finished (3.3a). `v2b_film` and the first
combined seed trained.

**Running** (2026-12-08 09:00): CV combined folds 2, 3, 4 and CV FiLM folds
0, 1. Fold 3 and the two FiLM folds should land the same day; folds 2 and 4
on 2026-12-09. Fold 2 is running at 50 min/epoch on voltwn2 against 25 on
voltwn3 and voltwn5 — the page-cache problem again, on the node with the
least memory to spare.

**Still queued.** CV FiLM folds 2–4, all five no-protein folds, the seed
replicates, and the rest of the per-TF bpnet-lite reference on v2b. All at
`--nice=10000` behind the group's variant-caller jobs.

### What was submitted

1. **Combined model** (`configs/k562_v2b_combined_s*.yaml`): hybrid with
   pooled queries + DBD only + residue dropout + 128-filter trunk, on v2b
   negatives, 3 seeds. FiLM on v2b restarted with enough memory.
2. **Seed replicates** of FiLM-DBD and hybrid-DBD (seeds 1, 2) to check the
   DBD result on the standard split.
3. **5-fold cross-validation over TFs** (`scripts/make_cv_folds.py`,
   `metadata/cv/`, `configs/cv/`). Every TF is held out twice:
   - *novel*: in the fold that holds out its whole family (families linked
     by multi-family TFs go together): 131 evaluations, 39 family groups;
   - *seen*: in another fold, while relatives stay in training: 208
     evaluations.
   - C2H2 zinc fingers (90 TFs) get only seen folds; holding them all out
     would unbalance the folds. Since each zinc finger binds its own motif,
     "seen family" is still a hard test for them, reported separately.

   Each fold trains the combined model, FiLM (the starting architecture) and
   no protein (155 training TFs each). `scripts/cv_stats.py` reports, per
   group, own protein vs `nearest`, vs shuffle, vs FiLM, vs no protein and vs
   per-TF bpnet-lite (rerun on v2b), with Wilcoxon p-values and 95% bootstrap
   intervals that resample whole families.
4. **DBD-swap test** (`scripts/make_chimeras.py`, `scripts/swap_test.py`):
   30 pairs of well-predicted training TFs from different families; each
   chimera is one TF carrying the other's DNA-binding region (60 chimeras,
   embedded with ESM-DBP). If predictions move toward the TF whose DBD the
   chimera carries, the model reads the binding domain rather than
   recognising the rest of the protein. Run on full-length and DBD-only models.

Expected compute: about 25 training runs on the 4–6 usable A4500s, roughly
3–4 days; all at low priority behind the group's other GPU work.

## 6. Next iteration (planned, not yet started)

The diagnosis from 3.3a and 3.3b is that the model has two routes to the
answer — recognising which TF this is, and reading its DNA-binding domain —
and nothing in the loss prefers the second. Cropping to the DBD works by
amputating the first route, which is blunt: it throws away information the
attention was using. Putting the preference in the objective instead:

1. **Protein-discriminative margin loss.** Every training example currently
   pairs a TF's DNA with its own protein, so the model is never penalised for
   giving the same answer with the wrong one — exactly what we measure at
   test time. For a fraction of each batch, run a second forward pass with a
   decoy protein and require the predictions to differ in the right
   direction. At a locus that is a peak for TF B and a negative for TF A, the
   ordering is already known, so the supervision is free. `engine.forward()`
   already takes a `protein_override`, and peak-set membership can be
   resolved at startup from the narrowPeak files, so the prepared arrays do
   not have to be rebuilt. Cost: one extra forward on part of the batch.
2. **Stochastic protein masking instead of hard cropping.** Randomise the
   flank (0–200 residues) and the dropout rate rather than fixing them, so
   extra-DBD signal is unreliable rather than absent. This should recover the
   accuracy the crop costs the hybrid while keeping its swap response.
3. **Select checkpoints on held-out-family loss.** Early stopping currently
   watches validation loss dominated by training TFs, so model selection
   itself rewards lookup. Hold out a few families from each fold's training
   set and early-stop on those.
4. **Information bottleneck on the conditioning signal.** Noise or a low-rank
   projection, so the protein channel cannot carry 166 identities. After 1
   and 2, since it trades capacity for generalization.

Sequencing: 1–3 are code and can be written and tested on CPU while the
cross-validation finishes. Do not preempt the folds — they are the evidence
base, and the new objective should be scored on them, not on the 14-TF split.
