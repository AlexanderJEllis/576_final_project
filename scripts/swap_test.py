"""DBD-swap test: do a model's predictions follow the DNA-binding domain?

    python scripts/swap_test.py --run runs/k562_v2_crossfilm357_p4 \
        [--chimeras metadata/chimeras] [--per-experiment 3000]

For every pair (A, B) from scripts/make_chimeras.py, the model predicts A's
and B's test-chromosome loci (peaks and an equal number of negatives) with
four proteins: A, B, A carrying B's DNA-binding region (A<-B) and B<-A.

  S(p)    auPRC on B's experiment minus auPRC on A's experiment with protein p:
          how much p's predictions look like B's binding rather than A's.
  shift   for A<-B: (S(A<-B) - S(A)) / (S(B) - S(A)); for B<-A the mirror
          image. 1 means the chimera binds like the TF whose DNA-binding region
          it carries, 0 like the TF whose remaining sequence it carries.
  r_dbd - r_rest
          Pearson r of the chimera's predicted log counts (over all loci of the
          pair) with the DBD donor's predictions, minus r with the other
          parent's. Positive means the predictions follow the DBD.

Pairs whose parents the model hardly tells apart (|S(B) - S(A)| < --min-gap)
are reported but left out of the shift summary. Writes <run>/swap_test.tsv.
"""

import argparse
import os

import numpy
import pandas
import torch
from scipy.stats import wilcoxon

from bindtrack import engine
from bindtrack.data import MultiTFDataset, fixed_subset
from bindtrack.train import build_bank, load_run


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--run", required=True)
	p.add_argument("--which", default="best")
	p.add_argument("--chimeras", default="metadata/chimeras")
	p.add_argument("--per-experiment", type=int, default=3000)
	p.add_argument("--min-gap", type=float, default=0.1)
	p.add_argument("--batch-size", type=int, default=128)
	p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	args = p.parse_args()

	torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
	model, _, cfg, meta = load_run(args.run, args.which, args.device)
	d = cfg["data"]
	pairs = pandas.read_csv(os.path.join(args.chimeras, "pairs.tsv"), sep="\t")
	chims = list(pairs.chim_ab) + list(pairs.chim_ba)
	proteins = list(meta["proteins"]) + chims
	cfg["data"]["dbd_table"] = os.path.join(args.chimeras, "protein_dbd.tsv")
	bank = build_bank(cfg, proteins).to(args.device).eval()
	pid = {q: i for i, q in enumerate(proteins)}

	rows = []
	for _, r in pairs.iterrows():
		ds = MultiTFDataset(d["prepared_dir"], d["genome_dir"], d["test_chroms"],
			splits=("train", "heldout"), experiments=[r.exp_a, r.exp_b],
			jitter=False, reverse_complement=False, split_file=d["split_file"])
		sub = fixed_subset(ds, args.per_experiment, 1.0)
		loader = torch.utils.data.DataLoader(sub, batch_size=args.batch_size,
			num_workers=4)
		ea, eb = ds.experiments.index(r.exp_a), ds.experiments.index(r.exp_b)
		res = {}
		for tag, prot in (("A", r.protein_a), ("B", r.protein_b),
			("AB", r.chim_ab), ("BA", r.chim_ba)):
			k = pid[prot]
			_, rec = engine.evaluate(model, bank, loader, args.device,
				cfg["train"]["dtype"], meta["count_loss_weight"],
				lambda pr, k=k: torch.full_like(pr, k))
			res[tag] = rec
		out = {"tf_a": r.tf_a, "tf_b": r.tf_b, "family_a": r.family_a,
			"family_b": r.family_b}
		S = {}
		for tag, rec in res.items():
			a = engine.summarize(rec, rec["exp"] == ea)["peak_auprc"]
			b = engine.summarize(rec, rec["exp"] == eb)["peak_auprc"]
			out["auprc_A_with_" + tag], out["auprc_B_with_" + tag] = a, b
			S[tag] = b - a
		gap = S["B"] - S["A"]
		out["gap"] = gap
		out["shift_AB"] = (S["AB"] - S["A"]) / gap
		out["shift_BA"] = (S["BA"] - S["B"]) / -gap
		lc = {t: res[t]["pred_logcount"] for t in res}
		corr = lambda x, y: float(numpy.corrcoef(x, y)[0, 1])
		out["rdiff_AB"] = corr(lc["AB"], lc["B"]) - corr(lc["AB"], lc["A"])
		out["rdiff_BA"] = corr(lc["BA"], lc["A"]) - corr(lc["BA"], lc["B"])
		rows.append(out)
		print("{tf_a}/{tf_b}: gap {gap:.3f} shift A<-B {shift_AB:.2f} "
			"B<-A {shift_BA:.2f} | r_dbd - r_rest {rdiff_AB:+.3f} {rdiff_BA:+.3f}"
			.format(**out), flush=True)

	df = pandas.DataFrame(rows)
	path = os.path.join(args.run, "swap_test.tsv")
	df.to_csv(path, sep="\t", index=False)
	ok = df[df.gap.abs() >= args.min_gap]
	shifts = numpy.concatenate([ok.shift_AB, ok.shift_BA])
	rdiff = numpy.concatenate([df.rdiff_AB, df.rdiff_BA])
	print("pairs: {} ({} with |gap| >= {})".format(len(df), len(ok), args.min_gap))
	if len(shifts):
		print("shift toward the DBD donor: median {:.2f} (IQR {:.2f}-{:.2f}), "
			"Wilcoxon vs 0 p={:.2g}".format(numpy.median(shifts),
			*numpy.percentile(shifts, [25, 75]), wilcoxon(shifts).pvalue))
	print("r_dbd - r_rest: median {:+.3f}, positive in {:.0%}, Wilcoxon p={:.2g}"
		.format(numpy.median(rdiff), (rdiff > 0).mean(), wilcoxon(rdiff).pvalue))
	print("wrote", path)


if __name__ == "__main__":
	main()
