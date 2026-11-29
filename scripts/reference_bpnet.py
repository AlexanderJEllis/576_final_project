"""Train a plain bpnet-lite BPNet on one experiment, then score it like BindTrack.

    python scripts/reference_bpnet.py --config configs/k562_v1.yaml \
        --experiment ENCSR000EGM --out-dir runs/k562_v1_bpnet

This is the per-TF baseline: one model per experiment, no protein input. It
trains with bpnet-lite's own PeakGenerator and `BPNet.fit` on the experiment's
prepared loci (peaks; background and other-TF loci as negatives), so it sees
the same examples as BindTrack. The best checkpoint (lowest validation loss) is
then evaluated on the test chromosomes with bindtrack.engine, the same code and
metrics as `bindtrack.evaluate`. Output:

  <out-dir>/<experiment>/bpnet.torch, bpnet.log      bpnet-lite checkpoint + log
  <out-dir>/<experiment>/eval.tsv                     one row, eval_none.tsv columns

`--collect` concatenates every eval.tsv into <out-dir>/eval_none.tsv.
"""

import argparse
import glob
import os

import pandas
import torch
from bpnetlite.bpnet import BPNet
from bpnetlite.io import PeakGenerator
from tangermeme.io import extract_loci

from bindtrack import engine
from bindtrack.config import load_config
from bindtrack.data import MultiTFDataset


def bed(loci):
	return pandas.DataFrame({"chrom": loci["chrom"], "start": loci["center"],
		"end": loci["center"] + 1})


class _NoProtein(torch.nn.Module):
	"""Lets engine.evaluate call a BPNet with BindTrack's signature."""

	def __init__(self, model):
		super().__init__()
		self.model = model

	def forward(self, X, X_ctl=None, P=None, P_mask=None):
		return self.model(X, X_ctl)


class _DummyBank(torch.nn.Module):
	def forward(self, idx):
		return None, None


def collect(out_dir):
	files = sorted(glob.glob(os.path.join(out_dir, "*", "eval.tsv")))
	df = pandas.concat([pandas.read_csv(f, sep="\t") for f in files])
	df.to_csv(os.path.join(out_dir, "eval_none.tsv"), sep="\t", index=False)
	print("collected", len(df), "experiments")


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--config", required=True)
	p.add_argument("--experiment")
	p.add_argument("--out-dir", required=True)
	p.add_argument("--max-epochs", type=int, default=100)
	p.add_argument("--early-stopping", type=int, default=10)
	p.add_argument("--collect", action="store_true")
	p.add_argument("--fasta", default="data/encode/reference/GRCh38_no_alt.ACGTN.fa",
		help="GRCh38 has 94 IUPAC ambiguity codes, which bpnet-lite's loader "
		"rejects; this copy has them as N (what BindTrack's genome store does)")
	args = p.parse_args()
	if args.collect:
		return collect(args.out_dir)

	cfg = load_config(args.config)
	d, t, m = cfg["data"], cfg["train"], cfg["model"]
	torch.manual_seed(t["seed"])
	device = t["device"]
	out = os.path.join(args.out_dir, args.experiment)
	os.makedirs(out, exist_ok=True)

	man = pandas.read_csv(d["manifest"], sep="\t").set_index("name")
	row = man.loc[args.experiment]
	loci = pandas.read_csv(os.path.join(d["prepared_dir"], args.experiment,
		"loci.tsv"), sep="\t", dtype={"chrom": str})
	signals = [row["signal_plus"], row["signal_minus"]]
	controls = [row["control_plus"], row["control_minus"]] if d["use_controls"] else None

	gen = PeakGenerator(peaks=bed(loci[loci.label == 1]),
		negatives=bed(loci[loci.label == 0]), sequences=args.fasta,
		signals=signals, controls=controls, chroms=d["training_chroms"],
		in_window=d["in_window"], out_window=d["out_window"],
		max_jitter=d["max_jitter"], negative_ratio=t["negative_ratio"],
		batch_size=t["batch_size"], random_state=t["seed"], verbose=False)

	valid = loci[loci.chrom.isin(d["validation_chroms"])]
	Xv, yv, cv = extract_loci(bed(valid), args.fasta, signals=signals,
		in_signals=controls, in_window=d["in_window"], out_window=d["out_window"])
	Xv = Xv.float()

	# bpnet-lite's default count-loss weight: mean per-strand peak count over
	# the output window (peak_signals carry max_jitter extra bases per side)
	J = d["max_jitter"]
	sig = gen.dataset.peak_signals
	clw = float(sig[:, :, J:sig.shape[-1] - J].sum(axis=-1).mean())
	name = os.path.join(out, "bpnet")
	model = BPNet(n_filters=m["n_filters"], n_layers=m["n_layers"],
		n_control_tracks=2 if controls else 0, count_loss_weight=clw,
		trimming=(d["in_window"] - d["out_window"]) // 2, name=name,
		verbose=True).to(device)
	opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
	model.fit(gen, opt, X_valid=Xv, X_ctl_valid=cv, y_valid=yv,
		max_epochs=args.max_epochs, batch_size=t["batch_size"], device=device,
		early_stopping=args.early_stopping)

	best = torch.load(name + ".torch", map_location=device, weights_only=False)
	split = row["split"]
	ds = MultiTFDataset(d["prepared_dir"], d["genome_dir"], d["test_chroms"],
		splits=(split,), experiments=[args.experiment], jitter=False,
		reverse_complement=False)
	loader = torch.utils.data.DataLoader(ds, batch_size=128, num_workers=4)
	_, rec = engine.evaluate(_NoProtein(best).eval(), _DummyBank(), loader,
		device, "float32", clw, protein_override_fn=lambda prot: prot)
	s = engine.summarize(rec)
	info = ds.index["experiments"][args.experiment]
	res = pandas.DataFrame([{"experiment": args.experiment, "tf": info["tf"],
		"family": info["family"], "tf_split": split} | s])
	res.to_csv(os.path.join(out, "eval.tsv"), sep="\t", index=False)
	print(res.T.to_string())


if __name__ == "__main__":
	main()
