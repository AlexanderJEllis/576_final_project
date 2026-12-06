"""Generalization statistics from the cross-validation folds.

    python scripts/cv_stats.py [--archs combined film none] [--cv-dir runs/cv] \
        [--bpnet runs/k562_v2b_bpnet] [--out runs/cv/cv_stats.tsv]

Each fold run (runs/cv/<arch>_f<k>, configs/cv/) evaluates its held-out TFs.
Every held-out evaluation is labelled by what that fold's training set
contains:

  novel  no training TF shares any DBD family with it
  seen   at least one training TF shares a family (C2H2 ZF reported apart,
         `seen_zf`, because zinc fingers each read their own motif)

For each architecture, group and metric the table gives the median with the
TF's own protein and paired differences, per TF, against:

  nearest   the most similar training TF's protein in the same run: > 0 means
            the model reads the new sequence rather than looking up a relative
  shuffle   a random protein in the same run
  <arch>    another architecture on the same fold (e.g. combined - film)
  bpnet     a bpnet-lite model trained on that TF itself (upper bound);
            also the median ratio own / bpnet

Each difference comes with the share of TFs where it is positive, a two-sided
Wilcoxon signed-rank p-value, and a 95% bootstrap interval for the median that
resamples family groups (TFs of one family are not independent), except that
zinc fingers are resampled one by one. Writes the table and, next to it,
cv_per_tf.tsv with every held-out evaluation.
"""

import argparse
import os

import numpy
import pandas
from scipy.stats import wilcoxon

METRICS = ["peak_auprc", "count_pearson_peaks", "profile_pearson_smooth"]
ZF = "C2H2 ZF"


def families(s):
	return {f.strip() for f in str(s).split(";") if f.strip()} - {"Unknown"}


def load_arch(cv_dir, arch, assignment, folds):
	rows = []
	for k in range(folds):
		run = os.path.join(cv_dir, "{}_f{}".format(arch, k))
		evs = {}
		for c in ("none", "nearest", "shuffle"):
			f = os.path.join(run, "eval_{}.tsv".format(c))
			if os.path.exists(f):
				evs[c] = pandas.read_csv(f, sep="\t").set_index("experiment")
		if "none" not in evs:
			print("missing", run)
			continue
		ev = evs["none"]
		train_fams = set().union(*ev[ev.tf_split == "train"].family.map(families))
		held = ev[ev.tf_split == "heldout"]
		for name, r in held.iterrows():
			fs = families(r.family)
			if not (fs & train_fams):
				group = "novel"
			else:
				group = "seen_zf" if fs == {ZF} else "seen"
			row = {"arch": arch, "fold": k, "experiment": name, "tf": r.tf,
				"family": r.family, "group": group,
				"cluster": r.tf if fs == {ZF} else assignment.loc[name, "group"]}
			for m in METRICS:
				row[m] = r[m]
				for c in ("nearest", "shuffle"):
					if c in evs:
						row["{}_{}".format(m, c)] = evs[c].loc[name, m]
			rows.append(row)
	return pandas.DataFrame(rows)


def boot_ci(d, clusters, n=2000, seed=0):
	rng = numpy.random.default_rng(seed)
	d = pandas.Series(d.values, index=clusters.values)
	groups = [d.loc[[c]].values for c in clusters.unique()]
	meds = []
	for _ in range(n):
		pick = rng.integers(len(groups), size=len(groups))
		meds.append(numpy.median(numpy.concatenate([groups[i] for i in pick])))
	return numpy.percentile(meds, [2.5, 97.5])


def compare(d, clusters):
	d = d.dropna()
	clusters = clusters.loc[d.index]
	if len(d) < 5:
		return {}
	lo, hi = boot_ci(d, clusters)
	return {"median": d.median(), "ci_lo": lo, "ci_hi": hi, "win": (d > 0).mean(),
		"p": wilcoxon(d).pvalue if (d != 0).any() else 1.0, "n": len(d)}


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--archs", nargs="+", default=["combined", "film", "none"])
	p.add_argument("--cv-dir", default="runs/cv")
	p.add_argument("--assignment", default="metadata/cv/assignment.tsv")
	p.add_argument("--folds", type=int, default=5)
	p.add_argument("--bpnet", default="runs/k562_v2b_bpnet")
	p.add_argument("--out", default="runs/cv/cv_stats.tsv")
	args = p.parse_args()

	assignment = pandas.read_csv(args.assignment, sep="\t").set_index("name")
	per = {a: load_arch(args.cv_dir, a, assignment, args.folds) for a in args.archs}
	per = {a: df for a, df in per.items() if len(df)}
	bp = None
	f = os.path.join(args.bpnet, "eval_none.tsv")
	if os.path.exists(f):
		bp = pandas.read_csv(f, sep="\t").set_index("experiment")

	key = ["fold", "experiment"]
	out = []
	for arch, df in per.items():
		df = df.set_index(key)
		for group in ["novel", "seen", "seen_zf"]:
			sub = df[df.group == group]
			if not len(sub):
				continue
			cl = sub["cluster"]
			for m in METRICS:
				base = {"arch": arch, "group": group, "metric": m,
					"n_tf": len(sub), "own": sub[m].median()}
				comps = {}
				for c in ("nearest", "shuffle"):
					col = "{}_{}".format(m, c)
					if col in sub:
						comps["vs_" + c] = sub[m] - sub[col]
				for other, odf in per.items():
					if other != arch:
						o = odf.set_index(key)[m].reindex(sub.index)
						comps["vs_" + other] = sub[m] - o
				if bp is not None:
					b = bp[m].reindex(sub.index.get_level_values("experiment"))
					b.index = sub.index
					comps["vs_bpnet"] = sub[m] - b
					base["ratio_bpnet"] = (sub[m] / b).median()
				for name, dser in comps.items():
					r = compare(dser, cl)
					if r:
						out.append(dict(base, comparison=name, **r))
	res = pandas.DataFrame(out)
	os.makedirs(os.path.dirname(args.out), exist_ok=True)
	res.to_csv(args.out, sep="\t", index=False)
	pandas.concat(per.values()).to_csv(os.path.join(os.path.dirname(args.out),
		"cv_per_tf.tsv"), sep="\t", index=False)
	with pandas.option_context("display.width", 250, "display.max_rows", 500):
		print(res.round(4).to_string(index=False))
	print("wrote", args.out)


if __name__ == "__main__":
	main()
