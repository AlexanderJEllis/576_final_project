# BindTrack experiment status

Snapshot: 2026-12-02, 17:00 CST. A shorter overview for the team is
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

### 1.3 Reading so far

- **The protein branch is used.** Every protein-conditioned run beats the
  protein-agnostic one by about 0.1 auPRC, and a random protein removes most
  of the gain.
- **Training TFs: one model matches 37 per-TF models** (v1 FiLM auPRC 0.909 vs
  bpnet-lite 0.923, median paired gap +0.001).
- **Held-out TFs: nearest-neighbour lookup, not sequence reading.** For
  held-out TFs, swapping in the most similar training TF's protein changes the
  result by about zero (wins about half the time) in v1 and v2, for both
  FiLM and cross-attention. Whatever transfer there is comes from "this
  protein looks like TF X". New-family TFs are weakest (v2 auPRC 0.53 vs 0.73).
- **Attention does not read the DBD** (`runs/*/attention_spread.tsv`): sharp
  heads put about 98% of their weight on one residue, usually outside the
  annotated DNA-binding domain; the rest are near uniform.
- **v2 is harder per TF.** On the 36 TFs in both datasets, v2 FiLM's train
  profile r is 0.571 vs 0.623 in v1. Profile r is computed on peaks only, so
  this is not the negatives: the same 64-filter trunk now serves 166 TFs.
- **Read depth is not the problem.** The 59 low-depth experiments score
  higher, not lower. Tagged constructs score lower than endogenous antibodies.
- **Early v2 epochs** (validation loss at equal epochs): cross-attention after
  1, 3, 5, 7 is slightly ahead of FiLM (724.7 vs 727.6 at epoch 4) and the
  hybrid was clearly ahead after one epoch (731.0 vs 745.2). Cross-attention
  costs about 10x FiLM per epoch.

## 2. Running and queued

GPU jobs run only on the A4500s (voltwn2, voltwn3, voltwn5;
`--constraint=A4500`). The Titans on voltml1 are too old for this torch build,
and the A40s on `largemem` fail with "CUDA unknown error" (tried 2026-12-02).
Training jobs ask for 48 GB: at 14 GB the data loader thrashed and the hybrid
ran 4–5x slower (6.2 h per epoch), so those two runs were cancelled and
restarted.

**Priority.** All BindTrack sbatch scripts set `--nice=10000`, so the jobs
yield to the group's other GPU work. Preemption is off, so a job that has
started keeps its GPU until it ends.

| job | run | config | status / purpose |
|---|---|---|---|
| 1104578 | v2 cross-attention after 1, 3, 5, 7 | `k562_v2_ca1357` | running, epoch 18, about 78 min/epoch; best so far 718.0 (epoch 14) |
| 1105652 | v2 hybrid after 1, 3, 5, 7 | `k562_v2_crossfilm1357` | running, about 1.9 h/epoch (may reach the 4-day limit before converging) |
| 1105653 | v1 hybrid after 1, 3, 5, 7 | `k562_v1_crossfilm1357` | running, about 20 min/epoch; 589.7 at epoch 4 |
| 1105654 | v2 hybrid after 3, 5, 7, queries pooled by 4 | `k562_v2_crossfilm357_p4` | running; cheaper attention, compare with 1105652 |
| 1105655 | same, DBD residues only + 10% residue dropout | `k562_v2_crossfilm357_p4_dbd` | queued; force reading the DBD, compare with 1105654 |
| 1105656 | v2 FiLM, DBD residues only + 10% residue dropout | `k562_v2_film_dbd` | queued; compare with `k562_v2_film` |
| 1105663 | v2 FiLM, 128-filter trunk | `k562_v2_film_f128` | queued; capacity, compare with `k562_v2_film` |
| 1105661 | v2b FiLM | `k562_v2b_film` | queued; v2b data is prepared. GC fix, compare with `k562_v2_film` |
| 1105662 (array 0–3) | per-TF bpnet-lite for all 223 v2 TFs | `runs/k562_v2_bpnet/` | queued last; upper bound |

Each training job runs the three test evaluations and the attention analysis
when it finishes.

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

## 3. Still to run and decisions pending

1. When the runs above finish:
   `.venv/bin/python scripts/summarize_eval.py runs/k562_v2_* --baseline runs/k562_v2_bpnet --out runs/v2_breakdown.tsv`
   (after collecting the baselines with
   `scripts/reference_bpnet.py --config configs/k562_v2.yaml --out-dir runs/k562_v2_bpnet --collect`).
   The key column is `*_vs_nearest` for the held-out groups: a positive gap
   is the first sign of sequence-level transfer.
2. Mutated-DBD augmentation (re-embedding mutated sequences with ESM-DBP) was
   not run. DBD cropping removes the non-DBD residues outright, which is the
   stronger version of "don't recognise the TF by its non-binding residues".
   Revisit if the DBD runs still show no gap over `nearest`.
3. If v2b changes FiLM materially, rerun the best fusion on v2b.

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
| `data/prepared_k562_v2/`, `data/prepared_k562_v2b/` | 5.0 GB each | v2 and v2b per-experiment arrays |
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
