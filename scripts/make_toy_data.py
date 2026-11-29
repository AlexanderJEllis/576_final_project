"""Generate a small synthetic dataset that exercises the full pipeline on CPU.

    python scripts/make_toy_data.py data/toy [scale]

scale (default 1) multiplies chromosome lengths; 1 is enough for tests, use
about 8 for a run long enough to check that training learns.

Four chromosomes of random sequence and four "TFs", each with its own motif
planted in the genome. Stranded read counts are drawn around the motif sites,
offset upstream on + and downstream on -, as in real ChIP-exo/ChIP-seq profiles.
Each TF gets a random per-residue "protein embedding". TF_D is held out; it is
a paralog of TF_A (same motif, embedding = TF_A's plus noise).

The result is a manifest, fasta, peaks, bigWigs, embeddings and a config
(configs/toy.yaml).
"""

import os
import sys

import numpy
import pyBigWig
import torch

rng = numpy.random.default_rng(0)
out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "data/toy")
os.makedirs(out, exist_ok=True)

SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
CHROMS = {c: int(n * SCALE) for c, n in
	{"chr1": 300_000, "chr2": 300_000, "chr3": 150_000, "chr4": 150_000}.items()}
BASES = numpy.array(list("ACGT"))
genome = {c: rng.integers(0, 4, n) for c, n in CHROMS.items()}

motifs = {"TF_A": "TGACTCAT", "TF_B": "CCAATCGG", "TF_C": "GGGATTTCC"}
tfs = {"TF_A": ("TF_A", "bZIP", "train"), "TF_B": ("TF_B", "NFY", "train"),
	"TF_C": ("TF_C", "RHD", "train"), "TF_D": ("TF_A", "bZIP", "heldout")}

emb_dir = os.path.join(out, "embeddings")
os.makedirs(emb_dir, exist_ok=True)
base_emb = {}
for tf in motifs:
	base_emb[tf] = torch.randn(int(rng.integers(80, 160)), 32)
	torch.save(base_emb[tf].half(), os.path.join(emb_dir, tf + ".pt"))
torch.save((base_emb["TF_A"] + 0.1 * torch.randn_like(base_emb["TF_A"])).half(),
	os.path.join(emb_dir, "TF_D.pt"))

# Plant motifs.
sites = {tf: [] for tf in motifs}
for c, n in CHROMS.items():
	for tf, m in motifs.items():
		code = numpy.searchsorted(BASES, list(m))
		for pos in rng.choice(numpy.arange(1500, n - 1500, 37), n // 3000,
			replace=False):
			genome[c][pos:pos+len(m)] = code
			sites[tf].append((c, int(pos + len(m) // 2), rng.gamma(2.0, 30)))

with open(os.path.join(out, "genome.fa"), "w") as f:
	for c, s in genome.items():
		f.write(">{}\n".format(c))
		seq = "".join(BASES[s])
		for i in range(0, len(seq), 80):
			f.write(seq[i:i+80] + "\n")


def write_bw(path, tracks):
	bw = pyBigWig.open(path, "w")
	bw.addHeader(list(CHROMS.items()))
	for c, v in tracks.items():
		bw.addEntries(c, 0, values=v.astype(numpy.float64).tolist(), span=1,
			step=1)
	bw.close()


x = numpy.arange(-60, 61)
shape = numpy.exp(-0.5 * (x / 8.0) ** 2)
rows = []
for name, (motif_tf, family, split) in tfs.items():
	plus = {c: rng.poisson(0.02, n).astype(float) for c, n in CHROMS.items()}
	minus = {c: rng.poisson(0.02, n).astype(float) for c, n in CHROMS.items()}
	peaks = []
	for c, center, strength in sites[motif_tf]:
		if name == "TF_D":
			strength *= 0.6  # paralog: same sites, weaker binding
		lam = strength * shape / shape.sum()
		plus[c][center - 20 + x] += rng.poisson(lam)
		minus[c][center + 20 + x] += rng.poisson(lam)
		peaks.append((c, center - 100, center + 100, 100))
	d = os.path.join(out, name)
	os.makedirs(d, exist_ok=True)
	write_bw(os.path.join(d, "plus.bw"), plus)
	write_bw(os.path.join(d, "minus.bw"), minus)
	ctl = {c: rng.poisson(0.05, n).astype(float) for c, n in CHROMS.items()}
	write_bw(os.path.join(d, "ctl_plus.bw"), ctl)
	write_bw(os.path.join(d, "ctl_minus.bw"), ctl)
	with open(os.path.join(d, "peaks.narrowPeak"), "w") as f:
		for c, s, e, summit in peaks:
			f.write("\t".join(map(str, [c, s, e, ".", 0, ".", 0, 0, 0, summit]))
				+ "\n")
	rows.append([name, name, name, family, split,
		os.path.join(d, "peaks.narrowPeak"), os.path.join(d, "plus.bw"),
		os.path.join(d, "minus.bw"), os.path.join(d, "ctl_plus.bw"),
		os.path.join(d, "ctl_minus.bw")])

with open(os.path.join(out, "manifest.tsv"), "w") as f:
	f.write("name\ttf\tprotein\tfamily\tsplit\tpeaks\tsignal_plus\tsignal_minus"
		"\tcontrol_plus\tcontrol_minus\n")
	for r in rows:
		f.write("\t".join(r) + "\n")

with open(os.path.join(out, "background.bed"), "w") as f:
	for c, n in CHROMS.items():
		for pos in rng.integers(1500, n - 1500, n // 1500):
			f.write("{}\t{}\t{}\n".format(c, pos, pos + 1))

cfg = """# Synthetic toy dataset written by scripts/make_toy_data.py.
data:
  manifest: {o}/manifest.tsv
  fasta: {o}/genome.fa
  genome_dir: {o}/genome
  prepared_dir: {o}/prepared
  embedding_dir: {o}/embeddings
  background_negatives: {o}/background.bed
  other_tf_negatives: 200
  training_chroms: [chr1, chr2]
  validation_chroms: [chr3]
  test_chroms: [chr4]
model:
  n_filters: 32
  n_layers: 6
  d_model: 32
  n_heads: 2
train:
  run_dir: {o}/runs/smoke
  batch_size: 32
  max_epochs: 3
  device: cpu
  num_workers: 0
  max_valid_examples_per_experiment: 200
  protein_dtype: float32
""".format(o=out)
os.makedirs("configs", exist_ok=True)
with open("configs/{}.yaml".format(os.path.basename(out)), "w") as f:
	f.write(cfg)
print("wrote", out, "and configs/{}.yaml".format(os.path.basename(out)))
