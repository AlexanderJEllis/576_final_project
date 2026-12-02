"""Break test-set results down by what kind of TF is being predicted.

    python scripts/summarize_eval.py runs/k562_v2_film runs/k562_v2_ca1357 \
        [--baseline runs/k562_v2_bpnet] [--out runs/v2_breakdown.tsv]

Every TF gets a `group`:
  train                 trained on (other chromosomes)
  heldout_seen_family   held out, but a training TF shares one of its DBD families
  heldout_new_family    held out, and no training TF shares a family (genuine transfer)
and the experiment's quality flags from metadata/encode_selection_v2.tsv
(`low_depth`: ENCODE "low read depth" warning; `construct`: tagged/endogenous).

For each run and group it reports medians of the test metrics with the true
protein, the gap to the `nearest` control (the most similar training TF's
protein; > 0 means the TF's own sequence helps beyond "looks like TF X"), the
fraction of TFs where the true protein wins, and the gap to the per-TF
bpnet-lite model if --baseline is given (an upper bound: that model was
trained on this TF).
"""

import argparse
import os

import pandas

METRICS = ["profile_pearson_smooth", "count_pearson_peaks", "peak_auprc"]


def families(s):
	return {f.strip() for f in str(s).split(";") if f.strip()}


def load(run, control):
	f = os.path.join(run, "eval_{}.tsv".format(control))
	return pandas.read_csv(f, sep="\t") if os.path.exists(f) else None


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("runs", nargs="+")
	p.add_argument("--selection", default="metadata/encode_selection_v2.tsv")
	p.add_argument("--baseline", default=None)
	p.add_argument("--out", default=None)
	args = p.parse_args()

	sel = pandas.read_csv(args.selection, sep="\t", keep_default_na=False) \
		.set_index("name")
	base = load(args.baseline, "none") if args.baseline else None
	if base is not None:
		base = base.set_index("experiment")[METRICS]

	rows = []
	for run in args.runs:
		ev = load(run, "none")
		if ev is None:
			print("skip", run, "(no eval_none.tsv)")
			continue
		train_fams = set().union(*ev[ev.tf_split == "train"].family.map(families))
		ev["group"] = ev.tf_split
		held = ev.tf_split == "heldout"
		new = ev.family.map(lambda f: not (families(f) & train_fams))
		ev.loc[held & new, "group"] = "heldout_new_family"
		ev.loc[held & ~new, "group"] = "heldout_seen_family"
		ev["low_depth"] = ev.experiment.map(lambda e: "low read depth" in
			sel.warnings.get(e, "")) if "warnings" in sel else False
		ev["construct"] = ev.experiment.map(lambda e: sel.construct.get(e, "?")) \
			if "construct" in sel else "?"
		ev = ev.set_index("experiment")
		near = load(run, "nearest")
		if near is not None:
			near = near.set_index("experiment")[METRICS]
		shuf = load(run, "shuffle")
		if shuf is not None:
			shuf = shuf.set_index("experiment")[METRICS]

		strata = [("group", g) for g in ["train", "heldout_seen_family",
			"heldout_new_family"]] + [("low_depth", True), ("low_depth", False),
			("construct", "tagged"), ("construct", "endogenous")]
		for col, val in strata:
			sub = ev[ev[col] == val]
			if not len(sub):
				continue
			r = {"run": os.path.basename(run.rstrip("/")), "stratum":
				"{}={}".format(col, val), "n_tf": len(sub)}
			for m in METRICS:
				r[m] = sub[m].median()
				if near is not None:
					d = sub[m] - near.loc[sub.index, m]
					r[m + "_vs_nearest"] = d.median()
					r[m + "_win_vs_nearest"] = (d > 0).mean()
				if shuf is not None:
					r[m + "_vs_shuffle"] = (sub[m] - shuf.loc[sub.index, m]).median()
				if base is not None:
					idx = sub.index.intersection(base.index)
					r[m + "_vs_bpnet"] = (sub.loc[idx, m] - base.loc[idx, m]).median() \
						if len(idx) else float("nan")
			rows.append(r)

	out = pandas.DataFrame(rows)
	if args.out:
		out.to_csv(args.out, sep="\t", index=False)
		print("wrote", args.out)
	show = ["run", "stratum", "n_tf"] + [c for c in out.columns if c.startswith(
		"peak_auprc") or c.startswith("count_pearson_peaks") and "win" not in c]
	with pandas.option_context("display.width", 250, "display.max_columns", 30):
		print(out[show].round(3).to_string(index=False))


if __name__ == "__main__":
	main()
