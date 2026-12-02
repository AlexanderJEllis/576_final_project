# BindTrack: progress summary

As of 2026-12-02. This is the short version for the team. The full record
(every run, job, data filter and file) is in
[`experiment_status.md`](experiment_status.md). Per-TF result tables are in
[`results/`](results/). The interactive explainer of the fusion blocks is
[`fusion_explainer.html`](fusion_explainer.html) (open it in a browser).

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

### 3.2 v2 (223 TFs): FiLM vs no protein

auPRC is not comparable between v1 and v2, because the negatives differ.

Paired per TF, FiLM minus no-protein; in brackets, the share of TFs where FiLM
is better:

| TF group | peak auPRC | count r at peaks | profile r |
|---|---|---|---|
| train (166) | +0.085 (98%) | +0.159 (100%) | +0.080 (99%) |
| held-out, seen family (43) | +0.016 (70%) | +0.083 (77%) | +0.005 (51%) |
| held-out, new family (14) | +0.019 (57%) | +0.084 (93%) | +0.004 (57%) |

Own protein minus `nearest` (auPRC):

| TF group | v1 FiLM | v2 FiLM |
|---|---|---|
| train | +0.099 | +0.049 |
| held-out | about 0 | about 0 |

### 3.3 What this means

1. **The protein input is used.** Conditioned models beat the no-protein
   model by about 0.1 auPRC on training TFs. A random protein removes most of
   that gain.
2. **One model matches many per-TF models on training TFs.** v1 FiLM
   (0.909) matches 37 separate bpnet-lite models (0.923); the median paired
   gap is +0.001.
3. **Transfer to held-out TFs is a nearest-neighbour lookup.** A held-out
   TF's own protein does no better than the most similar training TF's
   protein, in v1 and v2, for FiLM and cross-attention alike.
   - What does transfer is mostly binding *strength* (count r +0.08), not
     *where* it binds (auPRC and profile shape about +0.01).
4. **Cross-attention does not read the DNA-binding domain.** The sharp heads
   put about 98% of their weight on a single residue, usually outside the
   annotated DBD. The remaining heads are near uniform.
5. **v2 is harder per TF.** On the 36 TFs in both datasets, profile r drops
   from 0.623 to 0.571. The same 64-filter trunk now serves 166 TFs, which
   suggests a capacity limit.
6. **Data quality strata.** Low-read-depth experiments score higher, not
   lower. Tagged constructs score lower than endogenous antibodies (auPRC
   0.675 vs 0.801).
7. **FiLM vs attention so far.** FiLM is the best or tied on most metrics
   and is about 10x cheaper per epoch than cross-attention.

## 4. Fixes and changes made along the way

**GC-matched negatives.** v2's negatives were poorly GC-matched (KS 0.097),
because tangermeme's non-overlapping tiling runs out of high-GC windows when
matching 223k peaks. `scripts/make_negatives.py --stride 529` uses
overlapping candidate windows, which brings KS down to 0.0076. Those
negatives are the v2b dataset.

**New model options,** aimed at forcing real sequence reading (all off by
default):

- `data.protein_region: dbd`: keep only DBD residues ±20.
- `train.residue_dropout`: randomly hide residues during training.
- `model.query_pool`: cheaper attention, computed once per k DNA positions.

**Compute.** Training jobs need 48 GB RAM; at 14 GB the data loader thrashed.
Only the A4500 GPUs work with our torch build: the Titans are too old, and the
A40s fail with "CUDA unknown error".

## 5. Running now / next

**Running:**

- v2 cross-attention (4 blocks), about 1 day in.
- v2 hybrid.
- v1 hybrid.
- v2 hybrid with pooled queries.

**Queued:**

- v2 hybrid and v2 FiLM on DBD residues only, with residue dropout.
- v2 FiLM with a 2x wider trunk (128 filters).
- FiLM on v2b (fixed negatives).
- Per-TF bpnet-lite baselines for all 223 v2 TFs.

**The key number to watch** is own-protein minus `nearest` on held-out
new-family TFs. A clearly positive value from the DBD-only runs would be the
first evidence that the model reads the protein sequence rather than looking
up a similar TF.

**Open items:**

- Mutated-DBD augmentation (not run).
- Rerun the best fusion on v2b if the fixed negatives change FiLM's numbers.
