"""Train a plain bpnet-lite BPNet on one experiment with bpnet-lite's own loader.

    python scripts/reference_bpnet.py --config configs/toy.yaml --experiment TF_A

This is the per-TF upper-bound baseline, and a cross-check that BindTrack's data
path reaches comparable numbers on the same data. It uses the experiment's
prepared loci (peaks; background and other-TF loci as negatives), so both
models see the same examples.
"""

import argparse
import os

import pandas
import torch
from bpnetlite.bpnet import BPNet
from bpnetlite.io import PeakGenerator
from bpnetlite.performance import calculate_performance_measures
from tangermeme.io import extract_loci
from tangermeme.predict import predict

from bindtrack.config import load_config


def bed(loci):
	return pandas.DataFrame({"chrom": loci["chrom"], "start": loci["center"],
		"end": loci["center"] + 1})


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--config", required=True)
	p.add_argument("--experiment", required=True)
	p.add_argument("--epochs", type=int, default=40)
	args = p.parse_args()

	cfg = load_config(args.config)
	d, t, m = cfg["data"], cfg["train"], cfg["model"]
	row = pandas.read_csv(d["manifest"], sep="\t").set_index("name").loc[args.experiment]
	loci = pandas.read_csv(os.path.join(d["prepared_dir"], args.experiment,
		"loci.tsv"), sep="\t", dtype={"chrom": str})
	signals = [row["signal_plus"], row["signal_minus"]]
	controls = [row["control_plus"], row["control_minus"]] if d["use_controls"] else None

	gen = PeakGenerator(peaks=bed(loci[loci.label == 1]),
		negatives=bed(loci[loci.label == 0]), sequences=d["fasta"],
		signals=signals, controls=controls, chroms=d["training_chroms"],
		in_window=d["in_window"], out_window=d["out_window"],
		max_jitter=d["max_jitter"], negative_ratio=t["negative_ratio"],
		batch_size=t["batch_size"], random_state=t["seed"])

	valid = loci[loci.chrom.isin(d["validation_chroms"])]
	Xv, yv, cv = extract_loci(bed(valid), d["fasta"], signals=signals,
		in_signals=controls, in_window=d["in_window"], out_window=d["out_window"])
	Xv = Xv.float()

	clw = gen.dataset.peak_signals.sum(axis=-1).mean().item()
	model = BPNet(n_filters=m["n_filters"], n_layers=m["n_layers"],
		n_control_tracks=2 if controls else 0, count_loss_weight=clw,
		trimming=(d["in_window"] - d["out_window"]) // 2,
		name=os.path.join(t["run_dir"], "reference_" + args.experiment),
		verbose=True).to(t["device"])
	os.makedirs(t["run_dir"], exist_ok=True)
	opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
	model.fit(gen, opt, X_valid=Xv, X_ctl_valid=cv, y_valid=yv,
		max_epochs=args.epochs, batch_size=t["batch_size"], device=t["device"])

	model.eval()
	logits, logcounts = predict(model, Xv, args=(cv,), batch_size=128,
		device=t["device"])
	peak = torch.tensor(valid.label.values == 1)
	meas = calculate_performance_measures(logits[peak], yv[peak], logcounts[peak],
		measures=["profile_pearson"])
	allm = calculate_performance_measures(logits, yv, logcounts,
		measures=["count_pearson"])
	print("reference {} valid: profile_pearson(peaks) {:.3f} count_pearson(all) {:.3f}"
		.format(args.experiment, meas["profile_pearson"].nanmean().item(),
		allm["count_pearson"].item()))


if __name__ == "__main__":
	main()
