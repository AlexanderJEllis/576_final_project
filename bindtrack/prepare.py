"""Build the training store from a manifest of ChIP-seq experiments.

    python -m bindtrack.prepare --config configs/example.yaml

The manifest is a TSV with one row per experiment and these columns:
  name           unique experiment id (e.g. ENCODE accession)
  tf             TF gene symbol; experiments sharing a TF never serve as
                 "other-TF" negatives for each other
  protein        protein id; embeddings are read from <embedding_dir>/<protein>.pt
  family         TF family (used for splits and reporting)
  split          "train" or "heldout" (held-out TFs are never trained on)
  peaks          narrowPeak (IDR thresholded peaks)
  signal_plus, signal_minus     stranded 5'-end read count bigWigs (bam2bw)
  control_plus, control_minus   same for the matched control (if use_controls)

For each experiment this writes <prepared_dir>/<name>/ with:
  loci.tsv     chrom, center, label (1 = peak), kind (0 peak, 1 background,
               2 other-TF peak)
  signal.npy   (n, 2, out_window + 2*max_jitter) float32
  control.npy  (n, 2, in_window + 2*max_jitter) float32 (if use_controls)

Signals are read with tangermeme's `extract_loci`, the same function bpnet-lite
uses. Sequences are not stored; they are read from the shared genome at train
time. For a sample of loci, prepare checks that the genome store returns the
same sequence that extract_loci read.
"""

import argparse
import json
import os

import numpy
import pandas
import torch
from tangermeme.io import extract_loci

from .config import load_config
from .genome import Genome, fasta_to_codes

REQUIRED = ["name", "tf", "protein", "family", "split", "peaks",
	"signal_plus", "signal_minus"]
CHUNK = 20000


def read_manifest(path, use_controls):
	m = pandas.read_csv(path, sep="\t", comment="#")
	cols = REQUIRED + (["control_plus", "control_minus"] if use_controls else [])
	missing = [c for c in cols if c not in m.columns]
	if missing:
		raise ValueError("manifest is missing columns: {}".format(missing))
	if m["name"].duplicated().any():
		raise ValueError("manifest names must be unique")
	bad = set(m["split"]) - {"train", "heldout"}
	if bad:
		raise ValueError("split must be train/heldout, got {}".format(bad))
	return m


def read_peaks(path, summits):
	df = pandas.read_csv(path, sep="\t", header=None, comment="#")
	df = df[~df[0].astype(str).str.startswith(("track", "browser"))]
	chrom, start, end = df[0].astype(str), df[1].astype(int), df[2].astype(int)
	center = start + (end - start) // 2
	if summits and df.shape[1] >= 10:
		summit = df[9].astype(int)
		center = numpy.where(summit >= 0, start + summit, center)
	out = pandas.DataFrame({"chrom": chrom.values, "start": start.values,
		"end": end.values, "center": numpy.asarray(center)})
	return out.drop_duplicates(["chrom", "center"]).reset_index(drop=True)


def read_bed_centers(path):
	df = pandas.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2],
		comment="#")
	return pandas.DataFrame({"chrom": df[0].astype(str),
		"center": (df[1] + (df[2] - df[1]) // 2).astype(int)})


def overlaps(chroms, centers, intervals, pad):
	"""True where center lies within any [start - pad, end + pad) of `intervals`."""
	hit = numpy.zeros(len(centers), dtype=bool)
	chroms, centers = numpy.asarray(chroms), numpy.asarray(centers)
	for chrom, iv in intervals.groupby("chrom"):
		idx = numpy.where(chroms == chrom)[0]
		if len(idx) == 0:
			continue
		s = numpy.sort(iv["start"].values - pad)
		e = numpy.maximum.accumulate(iv["end"].values[numpy.argsort(
			iv["start"].values)] + pad)
		j = numpy.searchsorted(s, centers[idx], side="right") - 1
		ok = j >= 0
		hit[idx[ok]] = centers[idx[ok]] < e[j[ok]]
	return hit


def to_storage(x, dtype):
	"""Cast tracks for storage. Integer dtypes are exact for read counts (bam2bw
	output) and halve the disk use; non-integer tracks must use float32."""
	dtype = numpy.dtype(dtype)
	if dtype.kind in "ui":
		if not numpy.array_equal(x, numpy.round(x)):
			raise ValueError("signal_dtype {} needs integer counts; these tracks "
				"are not integers, use float32".format(dtype))
		info = numpy.iinfo(dtype)
		if x.max(initial=0) > info.max:
			raise ValueError("counts exceed {} range".format(dtype))
	return x.astype(dtype)


def prepare_experiment(row, d, chroms, peaks_by_name, manifest, rng, genome,
	fasta):
	J, W_in, W_out = d["max_jitter"], d["in_window"], d["out_window"]

	peaks = peaks_by_name[row["name"]]
	peaks = peaks[peaks["chrom"].isin(chroms)]
	if d["max_peaks_per_experiment"] and len(peaks) > d["max_peaks_per_experiment"]:
		peaks = peaks.sample(d["max_peaks_per_experiment"], random_state=rng)

	# Every peak of this TF, across all its experiments, so that "negatives"
	# never sit on a real binding site of the same TF.
	same_tf = manifest.loc[manifest["tf"] == row["tf"], "name"]
	tf_peaks = pandas.concat([peaks_by_name[n] for n in same_tf])
	pad = W_out // 2 + J

	parts = [pandas.DataFrame({"chrom": peaks["chrom"].values,
		"center": peaks["center"].values, "label": 1, "kind": 0})]

	if d["background_negatives"]:
		bg = read_bed_centers(d["background_negatives"])
		bg = bg[bg["chrom"].isin(chroms)]
		bg = bg[~overlaps(bg["chrom"], bg["center"], tf_peaks, pad)]
		n = d["background_negatives_per_experiment"]
		if n and len(bg) > n:
			bg = bg.sample(n, random_state=rng)
		parts.append(bg.assign(label=0, kind=1))

	if d["other_tf_negatives"]:
		others = manifest.loc[manifest["tf"] != row["tf"], "name"]
		if len(others):
			op = pandas.concat([peaks_by_name[n] for n in others])
			op = op[op["chrom"].isin(chroms)].drop_duplicates(["chrom", "center"])
			op = op[~overlaps(op["chrom"], op["center"], tf_peaks, pad)]
			n = min(d["other_tf_negatives"], len(op))
			op = op.sample(n, random_state=rng)
			parts.append(pandas.DataFrame({"chrom": op["chrom"].values,
				"center": op["center"].values, "label": 0, "kind": 2}))

	loci = pandas.concat(parts, ignore_index=True)
	signals = [row["signal_plus"], row["signal_minus"]]
	controls = [row["control_plus"], row["control_minus"]] if d["use_controls"] \
		else None

	kept_loci, sig_chunks, ctl_chunks = [], [], []
	checked = False
	for c in range(0, len(loci), CHUNK):
		chunk = loci.iloc[c:c+CHUNK]
		bed = pandas.DataFrame({"chrom": chunk["chrom"].values,
			"start": chunk["center"].values, "end": chunk["center"].values + 1})
		out = extract_loci(loci=bed, sequences=fasta, signals=signals,
			in_signals=controls, in_window=W_in, out_window=W_out,
			max_jitter=J, exclusion_lists=d["exclusion_lists"],
			ignore=list("QWERYUIOPSDFHJKLZXVBNM"), return_mask=True)
		X, y = out[0], out[1]
		mask = out[-1].numpy()
		kept = chunk[mask]

		if not checked and len(kept):
			for i in rng.choice(len(kept), size=min(16, len(kept)), replace=False):
				r = kept.iloc[i]
				start = int(r["center"]) - W_in // 2 - J
				ref = genome.one_hot(r["chrom"], start, start + W_in + 2 * J)
				if not numpy.array_equal(ref, X[i].numpy().astype(numpy.float32)):
					raise RuntimeError("genome store disagrees with extract_loci at "
						"{}:{}; rebuild genome_dir from the same fasta".format(
						r["chrom"], r["center"]))
			checked = True

		kept_loci.append(kept)
		sig_chunks.append(y.numpy().astype(numpy.float32))
		if controls is not None:
			ctl_chunks.append(out[2].numpy().astype(numpy.float32))

	kept = pandas.concat(kept_loci, ignore_index=True)
	sig = numpy.concatenate(sig_chunks)
	sig = numpy.nan_to_num(sig, nan=0.0)

	# bpnet-lite's PeakGenerator drops peaks with counts above 1.2x the 99th
	# percentile; apply the same rule.
	totals = sig[:, :, J:J+W_out].sum(axis=(1, 2))
	is_peak = kept["label"].values == 1
	thresh = 1.2 * numpy.quantile(totals[is_peak], 0.99) if is_peak.any() else numpy.inf
	keep = ~(is_peak & (totals > thresh))

	out_dir = os.path.join(d["prepared_dir"], row["name"])
	os.makedirs(out_dir, exist_ok=True)
	kept[keep].to_csv(os.path.join(out_dir, "loci.tsv"), sep="\t", index=False)
	numpy.save(os.path.join(out_dir, "signal.npy"), to_storage(sig[keep],
		d["signal_dtype"]))
	if controls is not None:
		ctl = numpy.nan_to_num(numpy.concatenate(ctl_chunks), nan=0.0)
		numpy.save(os.path.join(out_dir, "control.npy"), to_storage(ctl[keep],
			d["signal_dtype"]))

	k = kept[keep]
	return {"n_peaks": int((k["label"] == 1).sum()),
		"n_background": int((k["kind"] == 1).sum()),
		"n_other_tf": int((k["kind"] == 2).sum()),
		"n_dropped_outliers": int((~keep).sum())}


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--config", required=True)
	p.add_argument("--only", nargs="*", help="prepare only these experiment names")
	p.add_argument("--task", type=int, default=None,
		help="prepare only the manifest row with this index (for array jobs)")
	p.add_argument("--genome-only", action="store_true",
		help="only build genome_dir (run once before array tasks)")
	p.add_argument("--index-only", action="store_true",
		help="only (re)write index.json from the per-experiment stats.json files")
	args = p.parse_args()

	cfg = load_config(args.config)
	d = cfg["data"]
	manifest = read_manifest(d["manifest"], d["use_controls"])
	chroms = d["training_chroms"] + d["validation_chroms"] + d["test_chroms"]

	if args.task is not None:
		args.only = [manifest["name"].iloc[args.task]]
	os.makedirs(d["prepared_dir"], exist_ok=True)
	if args.index_only:
		write_index(manifest, d)
		return

	if not os.path.isdir(d["genome_dir"]) or not os.listdir(d["genome_dir"]):
		if args.task is not None:
			raise RuntimeError("build genome_dir first (run prepare without --task)")
		print("Writing genome codes to", d["genome_dir"])
		fasta_to_codes(d["fasta"], d["genome_dir"], chroms=set(chroms))
	genome = Genome(d["genome_dir"])
	if args.genome_only:
		return

	proteins = sorted(manifest["protein"].unique())
	for prot in proteins:
		f = os.path.join(d["embedding_dir"], "{}.pt".format(prot))
		if not os.path.exists(f):
			raise FileNotFoundError("missing embedding {}; run bindtrack.embed"
				.format(f))

	peaks_by_name = {r["name"]: read_peaks(r["peaks"], d["summits"])
		for _, r in manifest.iterrows()}

	for i, row in manifest.iterrows():
		if args.only and row["name"] not in args.only:
			continue
		rng = numpy.random.RandomState(cfg["train"]["seed"] + i)
		stats = prepare_experiment(row, d, chroms, peaks_by_name, manifest, rng,
			genome, d["fasta"])
		with open(os.path.join(d["prepared_dir"], row["name"], "stats.json"),
			"w") as f:
			json.dump(stats, f)
		print(row["name"], stats, flush=True)

	if args.task is None:
		write_index(manifest, d)


def write_index(manifest, d):
	"""index.json lists every manifest experiment that has been prepared."""
	index = {"in_window": d["in_window"], "out_window": d["out_window"],
		"max_jitter": d["max_jitter"], "use_controls": d["use_controls"],
		"proteins": sorted(manifest["protein"].unique()), "experiments": {}}
	for _, row in manifest.iterrows():
		f = os.path.join(d["prepared_dir"], row["name"], "stats.json")
		if not os.path.exists(f):
			print("not prepared:", row["name"])
			continue
		with open(f) as fh:
			stats = json.load(fh)
		index["experiments"][row["name"]] = {k: row[k] for k in
			["tf", "protein", "family", "split"]} | stats
	with open(os.path.join(d["prepared_dir"], "index.json"), "w") as f:
		json.dump(index, f, indent=2)
	print("index:", len(index["experiments"]), "experiments")


if __name__ == "__main__":
	torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
	main()
