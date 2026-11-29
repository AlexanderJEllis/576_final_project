# BindTrack experiment status

Snapshot: 2026-11-29, 14:45 CST. Branch `bindtrack-pipeline`. Everything under
`runs/`, `data/` and `logs/` is gitignored. This file is the record of what
those directories hold.

All metrics are on the test chromosomes (chr1, chr3, chr6), as medians over
experiments:

- **profile r (smooth)** is the per-base profile Pearson on peaks, with the
  observed profile Gaussian-smoothed (sigma 7). This is the convention in BPNet
  papers.
- **count r (peaks)** is the Pearson of predicted vs observed log total counts,
  on peaks only.
- **auPRC** separates peaks from negatives using predicted counts.

The negatives are GC-matched background plus other TFs' peaks.

## 1. Completed

### 1.1 K562 v1 dataset: 49 experiments, 37 training TFs, 12 held-out TFs

| model | job | TF split | profile r (smooth) | count r (peaks) | auPRC |
|---|---|---|---|---|---|
| BindTrack, cross-attention after layers 3 and 7 (`k562_v1.yaml`) | 1092586 | train | 0.600 | 0.689 | 0.899 |
| | | held-out | 0.535 | 0.572 | 0.814 |
| Protein-agnostic, `fusion: none` (`k562_v1_none.yaml`) | 1095034 | train | 0.507 | 0.478 | 0.777 |
| | | held-out | 0.502 | 0.449 | 0.712 |
| Per-TF bpnet-lite, one model per TF (34 of 49 done) | 1095040 | train (26) | 0.594 | 0.700 | 0.912 |
| | | held-out (8) | 0.612 | 0.663 | 0.881 |

The protein controls on the cross-attention model use the same trained model.
Only the protein given at test time changes.

| protein given | TF split | profile r (smooth) | count r (peaks) | auPRC |
|---|---|---|---|---|
| own (normal) | train | 0.600 | 0.689 | 0.899 |
| closest *other* training TF (`nearest`) | train | 0.464 | 0.552 | 0.784 |
| random (`shuffle`) | train | 0.404 | 0.311 | 0.709 |
| own (normal) | held-out | 0.535 | 0.572 | 0.814 |
| closest training TF (`nearest`) | held-out | 0.497 | 0.533 | 0.733 |
| random (`shuffle`) | held-out | 0.400 | 0.338 | 0.634 |

The closest TF is chosen by the cosine similarity of mean-pooled ESM-DBP
embeddings. The pairings are in `runs/k562_v1_crossattn/nearest_proteins.tsv`.

**Reading so far:**

- **The protein branch is used.** Cross-attention beats the protein-agnostic
  model by about 0.1 on every metric. Swapping in a random or related protein
  removes most of that gain.
- **Training TFs: one multi-TF model matches per-TF bpnet-lite.** These are
  the 26 TFs paired so far. The profile is equal (0.597 vs 0.594). auPRC is
  slightly lower (0.895 vs 0.912); BindTrack is better on 6 of 26 TFs.
- **Held-out TFs: partial zero-shot transfer.** The per-TF bpnet-lite model is
  an oracle here, because it was trained on that TF's own ChIP-seq.
  BindTrack's auPRC closes about 60% of the gap between protein-agnostic and
  oracle.
  - Most of that transfer comes from looking up a paralog: the closest training
    TF's protein scores almost as well as the TF's own protein.
  - Exception: BHLHE40 (auPRC 0.83 with its own protein vs 0.67 with the
    closest).
  - Weak: the RFX family, which has no training member (auPRC 0.41–0.47).
- **Capacity.** The cross-attention run was still improving at epoch 39, and
  training loss stayed close to validation loss. The 128-filter variant
  (section 2) tests whether more capacity helps.

Per-experiment tables:

- `runs/k562_v1_crossattn/eval_{none,shuffle,nearest}.tsv`
- `runs/k562_v1_none/eval_*.tsv`
- `runs/k562_v1_bpnet/<experiment>/eval.tsv`

Training curves are in `runs/*/log.tsv`.

### 1.2 Other finished steps

- **Re-evaluation of the v1 cross-attention run** (job 1095033). It added the
  smoothed profile metric, the peak-only count metric and the `nearest`
  control.
- **v2 selection** (`metadata/encode_selection_v2.tsv`) and **UniProt
  sequences** (`metadata/proteins_v2.{fa,tsv}`), both committed in 71b9c28.
  See section 4.
- **IUPAC-masked FASTA.** `data/encode/reference/GRCh38_no_alt.ACGTN.fa`
  replaces the 94 ambiguity codes in GRCh38 with N. bpnet-lite's loader
  rejects those codes; BindTrack's genome store already treats them as N.

## 2. Running and queued

GPU jobs run only on the A4500 nodes (`--constraint=A4500`). The Titan GPUs on
voltml1 are too old for this torch build, and voltwn2 is drained, so 4 GPUs
are available.

| job | what | config / output | state at snapshot | estimate |
|---|---|---|---|---|
| 1095040_0 | per-TF bpnet-lite, last 9 TFs | `runs/k562_v1_bpnet/` | running | ~1 h |
| 1095520 | rerun of the 6 baselines that failed before the IUPAC fix | same | waits for 1095040 | ~1 h after |
| 1095425 | cross-attention after layer 7 only | `configs/k562_v1_ca7.yaml` | epoch 10/40, ~6.4 min/epoch | ~3.5 h |
| 1095426 | cross-attention after layers 1, 3, 5, 7 | `configs/k562_v1_ca1357.yaml` | epoch 1/40, ~18 min/epoch | ~12 h |
| 1095427 | FiLM (pooled protein) after layers 3 and 7 | `configs/k562_v1_film.yaml` | just started | ~3–5 h |
| 1095428 | cross-attention after 3 and 7, 128-filter trunk | `configs/k562_v1_ca37_f128.yaml` | queued for a GPU | ~10–15 h after start |
| 1095429 | cross-attention after 3 and 7, d_model 256, 8 heads | `configs/k562_v1_ca37_d256.yaml` | queued for a GPU | ~8–12 h after start |
| 1095431 | ESM-DBP embeddings for the v2 proteins | `data/embeddings/` | queued for a GPU | ~30 min |
| 1095430 | v2 downloads + `bam2bw` (348 tasks, 10 at a time) | `data/encode/{peaks,bigwig}/` | 72 done; 102/223 experiment and 15/125 control tracks present | finishes tonight, ~6 h |
| 1095432 → 1095433 → 1095434 | v2 manifest, GC negatives, per-experiment prepare (array), index | `metadata/manifest_v2.tsv`, `data/prepared_k562_v2/` | waits for 1095430 | ~2–3 h after downloads |

Each sweep job runs the three test evaluations when training ends:
`eval_none.tsv`, `eval_shuffle.tsv` and `eval_nearest.tsv`.

## 3. Still to run

1. When 1095520 finishes, collect the baselines into
   `runs/k562_v1_bpnet/eval_none.tsv`:
   `.venv/bin/python scripts/reference_bpnet.py --config configs/k562_v1.yaml --out-dir runs/k562_v1_bpnet --collect`.
2. Compare the sweep runs with each other, with `none` and with the per-TF
   baselines. Pick the fusion configuration on validation loss, not on the test
   numbers.
3. Set the model block in `configs/k562_v2.yaml` to the winning configuration.
   It currently holds the v1 setting as a placeholder. Then submit:
   `sbatch -c 10 --mem=96G -t 3-00:00:00 scripts/train.sbatch configs/k562_v2.yaml`.
   - That run is about 0.9M examples per epoch (4,000 peaks per experiment ×
     166 training TFs, plus negatives), roughly 15–20 h for 40 epochs.
4. Train v2 baselines: `configs/k562_v2_none.yaml` (not written yet) and the
   per-TF bpnet-lite models
   (`sbatch --array=0-3 scripts/reference_bpnet.sbatch configs/k562_v2.yaml runs/k562_v2_bpnet`).
5. Analysis for the report:
   - held-out TFs whose family has a training member vs held-out families
     with none
   - endogenous vs tagged experiments
   - with vs without the low-read-depth flag

## 4. Data on hand

### 4.1 Tracked in git (`metadata/`)

| file | contents |
|---|---|
| `encode_selection.tsv` | v1: 49 experiments, hand-picked across 8 DNA-binding families, 37 train / 12 held-out |
| `proteins.{fa,tsv}`, `manifest.tsv` | v1 Swiss-Prot sequences and file manifest |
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

### 4.2 On disk, gitignored (`data/`, about 25 GB plus BAMs in flight)

| path | size | contents |
|---|---|---|
| `data/encode/reference/` | 1.8 GB | GRCh38 no-alt FASTA from NCBI (md5-checked) plus the IUPAC-masked copy, `.fai`, chrom sizes, ENCODE blacklist ENCFF356LFX |
| `data/encode/bigwig/` | 19 GB, growing | stranded **read-count** bigWigs, 264 files: all of v1 plus the v2 tracks finished so far |
| `data/encode/peaks/` | 83 MB | IDR thresholded narrowPeaks, including candidates rejected by the peak filter |
| `data/encode/tmp/` | ~48 GB, transient | BAMs being converted; each task deletes its own |
| `data/encode/gc_negatives.bed` | small | v1 GC-matched background (143,986 regions) |
| `data/genome_grch38/` | 816 MB | genome stored as uint8 codes (memmap), shared by all datasets |
| `data/prepared_k562_v1/` | 1.3 GB | v1 per-experiment loci, signal and control arrays (uint16 counts) |
| `data/embeddings/` | 58 MB | ESM-DBP per-residue embeddings, fp16, 49 proteins (v2 adds 174) |
| `data/esm_dbp/` | | ESM-DBP checkpoint |
| `runs/` | 49 MB | checkpoints, logs and evaluation tables |

**Signal is counts, not fold change.** Every track comes from ENCODE's
filtered, deduplicated GRCh38 BAMs (`output_type: alignments`). The BAMs are
md5-checked and converted with bpnet-lite's `bam2bw`, which counts read
5′ ends per strand. ENCODE's fold-change and p-value bigWigs are never
downloaded. `bindtrack.prepare` refuses non-integer signal when it stores
uint16. That fits the multinomial profile loss and the log-count loss.

Filesystem: /gpfs0 is 97% full, with 7.0 TB free. The v2 download keeps at
most about 150 GB of BAMs on disk at once. `.uv-cache/` (3.3 GB) can be
deleted.

## 5. How to check progress

```bash
squeue -u $USER
column -t runs/k562_v1_ca7/log.tsv | cut -c1-200          # any sweep run
ls runs/k562_v1_bpnet/*/eval.tsv | wc -l                   # baselines done (of 49)
sacct -j 1095430 -X -n --format=State | sort | uniq -c     # v2 download tasks
```
