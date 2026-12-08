# Poster figure placement

Against `576-Poster-for-final-project.pdf` on Box (uploaded 2026-12-08 08:56).
Figures here are copies of `docs/figures/`, renamed by the slot they are meant
for. Use the **PDF** versions — they are vector and stay sharp at poster size.
Each figure has a `.tsv` beside it holding exactly the numbers plotted.

## Read this first

**Sections 3, 4, 5 and the reference list are still the Genigraphics template's
placeholder content** — they describe a 128-qubit quantum-classical pipeline
benchmarked on ImageNet, a Variational Quantum Eigensolver, noise cancellation
at 15 mK, and two invented citations. None of it is ours. All of it has to go.

Sections 1 (Abstract) and 2 (Background & Motivation) are real and in good
shape. The abstract already carries the preliminary-results sentence, and
panel 2c's claim that BindTrack "works on unseen TFs" is exactly what
`sec4b` and `sec4c` now support with data.

## Section 3 — Experimentation / Model

Replace the photograph of the dilution refrigerator.

| file | role | note |
|---|---|---|
| `sec3_model_fusion_ablation` | main figure | how the protein enters the trunk, and which of eight designs won |
| `sec3_attention_on_dbd` | small, beside or under it | why the final model is fed only the DNA-binding domain |

Replace "Experimental Setup" with the real one:

1. 223 K562 ChIP-seq experiments from ENCODE, 166 TFs trained on, 57 held out
2. DNA (2114 bp) through a BPNet trunk; ESM-DBP per-residue protein embeddings
   injected by cross-attention and per-position scale/shift
3. Test on held-out chromosomes (chr1, chr3, chr6); controls substitute the
   nearest training relative's protein, or a shuffled one

Replace "Methodology Notes" with the evaluation design:

- Every TF is scored twice on identical loci, so all comparisons are paired
  (Wilcoxon signed-rank, not a t-test)
- 5-fold cross-validation over TFs, folds split by DBD family, so a held-out
  TF can be scored with or without a relative in training
- Bootstrap intervals resample family groups, since TFs of one family are not
  independent

## Section 4 — Results

Replace the "Classical Descent vs Quantum Optimization" chart and its caption.

| file | role | the claim it carries |
|---|---|---|
| `sec4a_one_model_vs_166` | top, headline | one model matches 166 individually trained ones — this is the figure the abstract's last sentence is about |
| `sec4b_generalization_cv` | below it | the protein is read, not looked up |
| `sec4c_dbd_swap` | third, or move to the bottom of section 3 | the causal version: transplant the DBD, the prediction follows |

The right column is narrow for three figures. If it will not fit, `sec4c` is
the one to move into the middle column — section 3 has room once the
photograph is gone.

### Caption text

**sec4a** — Per-TF peak auPRC on held-out chromosomes. One protein-conditioned
model (cross-attention + per-position scale/shift, pooled DNA queries) against
bpnet-lite models trained on one TF each. 119 of 166 TFs above the line, median
+0.010, p = 8e-09 (paired Wilcoxon). Conditioning rescues the TFs whose own
model is weak rather than beating strong ones.

**sec4b** — Cross-validated gain from the TF's own protein over the nearest
training relative's, 95 % bootstrap intervals resampling family groups. With no
relative in training (n = 54) the TF's own sequence is worth +0.028 auPRC
(p < 0.001) and +0.092 count r; where a relative is in training (n = 46) the
substitution costs nothing (+0.003, p = 0.93). **2 of 5 folds complete.**

**sec4c** — 30 chimeras, each TF A's protein carrying TF B's DNA-binding
region. A shift of 1 means the prediction behaves like the DBD donor. Models
given the cropped domain follow the swap (median 0.68–0.81) where models given
the full-length protein largely do not (0.26–0.32).

**sec3_model_fusion_ablation** — Median peak auPRC over the 166 training TFs
for each conditioning design. Quote the paired statistic in the text (+0.010,
72 % of TFs, p = 8e-09), not the difference of medians.

**sec3_attention_on_dbd** — Attention mass on annotated DNA-binding-domain
residues per TF. Full-length input 0.22, cropped 0.41.

## Section 5 — Conclusion

No figure. Replace the quantum text with something like:

> A single protein-conditioned model matches 166 individually trained ones, and
> on TFs whose family it has never seen it gains from reading the TF's own
> sequence rather than substituting a relative's. Transplanting a DNA-binding
> domain moves the prediction with it, so the model is reading the domain, not
> fingerprinting the protein. Remaining work: finishing the cross-validation,
> replicate seeds, and training against decoy proteins so the objective
> rewards reading rather than recall.

## References

The two placeholder citations are invented and must be removed. The real ones:

- Avsec et al. 2021, *Base-resolution models of transcription-factor binding
  reveal soft motif syntax* (BPNet) — already cited in panel 2c
- Tahmid et al. 2025 (TransBind) — already cited in panel 2c
- ESM-DBP, for the protein embeddings
- ENCODE Project Consortium, for the data
