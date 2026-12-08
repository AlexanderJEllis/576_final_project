"""Poster figures.

    python scripts/plot_figures.py [--out-dir docs/figures] [--formats png pdf]

Each figure is written as <name>.png (300 dpi) and <name>.pdf, plus a
<name>.tsv with exactly the numbers that were plotted, so a caption can be
checked against the figure without rerunning anything.

  fig1_architecture   test auPRC on training TFs for each fusion variant,
                      against the per-TF bpnet-lite baseline
  fig2_generalization cross-validated gain from the TF's own protein over the
                      nearest training relative's, split by whether a relative
                      was in the training set
  fig3_swap           DBD-swap chimeras: how far the prediction moves toward
                      the TF that donated the DNA-binding domain
  fig4_vs_bpnet       one conditioned model against 166 individually trained
                      models, per TF
  fig5_attention      where cross-attention puts its mass, full-length protein
                      vs DBD-cropped
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy
import pandas
import scipy.stats as st

# dataviz reference palette, light mode, categorical slots 1-3. Validated
# all-pairs (worst CVD dE 12.6, normal-vision 23.0); the orange and aqua sit
# below 3:1 on white, so every figure carries visible direct labels.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d8d8d8"

MIN_GAP = 0.1   # swap_test.py --min-gap
XLIM = (-0.5, 1.5)

METRICS = [("peak_auprc", "peak auPRC"),
	("count_pearson_peaks", "count r"),
	("profile_pearson_smooth", "profile r")]


def style():
	plt.rcParams.update({
		"figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
		"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
		"axes.edgecolor": INK2, "axes.linewidth": 0.8,
		"axes.labelcolor": INK, "text.color": INK,
		"xtick.color": INK2, "ytick.color": INK2,
		"xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
		"axes.spines.top": False, "axes.spines.right": False,
		"grid.color": GRID, "grid.linewidth": 0.6,
		"legend.frameon": False, "legend.fontsize": 8.5,
		"figure.facecolor": "white", "axes.facecolor": "white"})


def save(fig, table, out_dir, name, formats):
	for ext in formats:
		fig.savefig(os.path.join(out_dir, "%s.%s" % (name, ext)))
	table.to_csv(os.path.join(out_dir, name + ".tsv"), sep="\t", index=False)
	plt.close(fig)
	print("wrote", os.path.join(out_dir, name), "(%s)" % ", ".join(formats))


def fams(s):
	return {f.strip() for f in str(s).split(";") if f.strip()}


def load_eval(run, control="none"):
	"""One run's per-TF test metrics, with the held-out TFs labelled by whether
	the training set contained a relative."""
	d = pandas.read_csv("runs/%s/eval_%s.tsv" % (run, control), sep="\t")
	trained = set().union(*d[d.tf_split == "train"].family.map(fams))
	held = d.tf_split == "heldout"
	new = d.family.map(lambda f: not (fams(f) & trained))
	d["group"] = numpy.where(held & new, "new_family",
		numpy.where(held, "seen_family", "train"))
	return d.set_index("experiment")


def bar_labels(ax, bars, values, fmt="%.3f", pad=0.004):
	for b, v in zip(bars, values):
		ax.text(b.get_x() + b.get_width() / 2, v + pad, fmt % v,
			ha="center", va="bottom", fontsize=8, color=INK)


# ----------------------------------------------------------------- figure 1

ARCHS = [
	("k562_v2_none", "no protein"),
	("k562_v2_film", "FiLM"),
	("k562_v2_film_f128", "FiLM, 128 filters"),
	("k562_v2_film_dbd", "FiLM, DBD only"),
	("k562_v2_ca1357", "cross-attention"),
	("k562_v2_crossfilm1357", "hybrid"),
	("k562_v2_crossfilm357_p4", "hybrid, pooled queries"),
	("k562_v2_crossfilm357_p4_dbd", "hybrid, pooled, DBD only"),
]


def fig_architecture(out_dir, formats):
	base = load_eval("k562_v2_bpnet")
	rows = []
	for run, label in ARCHS:
		d = load_eval(run)
		m = d["group"] == "train"
		ix = d.index[m].intersection(base.index)
		diff = (d.loc[ix, "peak_auprc"] - base.loc[ix, "peak_auprc"]).dropna()
		rows.append({"run": run, "label": label, "n_tf": int(m.sum()),
			"peak_auprc": d.loc[m, "peak_auprc"].median(),
			"vs_bpnet_median": diff.median(),
			"vs_bpnet_win": (diff > 0).mean(),
			"vs_bpnet_p": st.wilcoxon(diff).pvalue})
	t = pandas.DataFrame(rows)
	# The reference is the same 166 TFs the bars are medians over, so the line
	# and the bars are comparable.
	d = load_eval("k562_v2_film")
	ref_ix = d.index[d["group"] == "train"].intersection(base.index)
	ref = base.loc[ref_ix, "peak_auprc"].median()

	# A dot plot, not bars: the interesting range is 0.64-0.78, and position
	# encoding reads honestly on an axis that does not start at zero.
	fig, ax = plt.subplots(figsize=(6.6, 3.5))
	y = numpy.arange(len(t))[::-1]
	cropped = ["DBD" in l for l in t.label]
	lo = t.peak_auprc.min() - 0.02
	for yi, v, c in zip(y, t.peak_auprc, cropped):
		ax.plot([lo, v], [yi, yi], color=GRID, lw=1.0, zorder=2)
		ax.plot(v, yi, "o", ms=8, color=ORANGE if c else BLUE,
			markeredgecolor="white", markeredgewidth=1.2, zorder=4)
		ax.text(v + 0.004, yi, "%.3f" % v, va="center", ha="left",
			fontsize=8, color=INK)
	ax.axvline(ref, color=INK2, lw=1.0, zorder=3)
	ax.text(ref, len(t) - 0.35, "  166 individually trained\n  models (%.3f)"
		% ref, ha="left", va="top", fontsize=8, color=INK2, linespacing=1.3)
	handles = [plt.Line2D([], [], ls="", marker="o", ms=8, color=BLUE,
			label="full-length protein"),
		plt.Line2D([], [], ls="", marker="o", ms=8, color=ORANGE,
			label="DNA-binding domain only")]
	ax.legend(handles=handles, loc="upper center", ncol=2,
		bbox_to_anchor=(0.5, -0.22), handletextpad=0.4, columnspacing=2.0)
	ax.set_yticks(y)
	ax.set_yticklabels(t.label)
	ax.set_xlim(lo, max(t.peak_auprc.max(), ref) + 0.022)
	ax.set_ylim(-0.7, len(t) - 0.3)
	ax.set_xlabel("median peak auPRC, held-out chromosomes (166 training TFs)")
	ax.set_title("Protein conditioning closes the gap to per-TF models",
		loc="left", color=INK)
	ax.xaxis.grid(True, zorder=0)
	ax.spines["left"].set_visible(False)
	ax.tick_params(axis="y", length=0)
	ax.set_axisbelow(True)
	save(fig, t, out_dir, "fig1_architecture", formats)
	return t


# ----------------------------------------------------------------- figure 2

def fig_generalization(out_dir, formats, arch="combined"):
	"""Cross-validated own-protein gain over the nearest training relative."""
	s = pandas.read_csv("runs/cv/cv_stats.tsv", sep="\t")
	s = s[(s.arch == arch) & (s.comparison == "vs_nearest")]
	groups = [("novel", "no relative in training", ORANGE),
		("seen", "relative in training", BLUE)]
	rows = []
	for key, label, _ in groups:
		for metric, mlabel in METRICS:
			r = s[(s.group == key) & (s.metric == metric)]
			if not len(r):
				continue
			r = r.iloc[0]
			rows.append({"group": key, "group_label": label, "metric": metric,
				"metric_label": mlabel, "n_tf": int(r.n_tf),
				"median": r["median"], "ci_lo": r.ci_lo, "ci_hi": r.ci_hi,
				"win": r.win, "p": r.p})
	t = pandas.DataFrame(rows)

	fig, ax = plt.subplots(figsize=(6.0, 3.3))
	x = numpy.arange(len(METRICS))
	w = 0.34
	for i, (key, label, color) in enumerate(groups):
		sub = t[t.group == key].set_index("metric").reindex([m for m, _ in METRICS])
		off = (i - 0.5) * (w + 0.02)
		bars = ax.bar(x + off, sub["median"], width=w, color=color,
			label="%s (n=%d)" % (label, int(sub.n_tf.iloc[0])), zorder=3)
		ax.errorbar(x + off, sub["median"],
			yerr=[sub["median"] - sub.ci_lo, sub.ci_hi - sub["median"]],
			fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=4)
		# Labels clear the whole interval, so they never sit on a cap.
		for b, v, hi, p in zip(bars, sub["median"], sub.ci_hi, sub.p):
			star = "p < 0.001" if p < 0.001 else ("p = %.3f" % p)
			ax.text(b.get_x() + b.get_width() / 2, hi + 0.005,
				"%+.3f\n%s" % (v, star), ha="center", va="bottom",
				fontsize=7.5, color=INK, linespacing=1.3)
	ax.axhline(0, color=INK2, lw=0.9)
	ax.set_xticks(x)
	ax.set_xticklabels([l for _, l in METRICS])
	ax.set_ylabel("own protein − nearest relative's protein")
	ax.set_ylim(-0.015, t.ci_hi.max() + 0.055)
	ax.set_title("Own protein beats a look-alike, most where it must",
		loc="left", color=INK)
	ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14),
		handletextpad=0.4, columnspacing=2.0)
	ax.yaxis.grid(True, zorder=0)
	ax.set_axisbelow(True)
	save(fig, t, out_dir, "fig2_generalization", formats)
	return t


# ----------------------------------------------------------------- figure 3

SWAP = [
	("k562_v2_film", "FiLM", False),
	("k562_v2_crossfilm357_p4", "hybrid", False),
	("k562_v2_film_dbd", "FiLM, DBD only", True),
	("k562_v2_crossfilm357_p4_dbd", "hybrid, DBD only", True),
]


def fig_swap(out_dir, formats):
	rows, series = [], []
	for run, label, cropped in SWAP:
		d = pandas.read_csv("runs/%s/swap_test.tsv" % run, sep="\t")
		# As in swap_test.py: a shift is only meaningful when the model tells
		# the two parent TFs apart in the first place.
		ok = d[d.gap.abs() >= MIN_GAP]
		shift = pandas.concat([ok.shift_AB, ok.shift_BA]).dropna()
		series.append((label, cropped, shift.clip(*XLIM).values, len(ok)))
		rows.append({"run": run, "label": label, "dbd_cropped": cropped,
			"n_pairs": len(d), "n_pairs_used": len(ok), "n_swaps": len(shift),
			"median_shift": float(numpy.median(shift)),
			"q1": float(numpy.percentile(shift, 25)),
			"q3": float(numpy.percentile(shift, 75)),
			"p_vs_zero": st.wilcoxon(shift).pvalue})
	t = pandas.DataFrame(rows)

	fig, ax = plt.subplots(figsize=(6.4, 3.4))
	rng = numpy.random.default_rng(0)
	for i, (label, cropped, v, n_pairs) in enumerate(series):
		color = ORANGE if cropped else BLUE
		ax.scatter(v, i + rng.uniform(-0.16, 0.16, len(v)), s=12,
			color=color, alpha=0.5, linewidths=0, zorder=3)
		med = numpy.median(v)
		ax.plot([med, med], [i - 0.28, i + 0.28], color=INK, lw=2.2, zorder=5)
		ax.text(XLIM[1] + 0.06, i, "%.2f" % med, va="center", ha="left",
			fontsize=9, color=INK)
	ax.axvline(0, color=INK2, lw=0.9)
	ax.axvline(1, color=INK2, lw=0.9)
	ax.text(-0.02, len(series) - 0.42, "ignores\nthe swap", fontsize=8,
		color=INK2, ha="right", va="top", linespacing=1.3)
	ax.text(1.02, len(series) - 0.42, "follows the\nswapped DBD", fontsize=8,
		color=INK2, ha="left", va="top", linespacing=1.3)
	ax.set_yticks(range(len(series)))
	ax.set_yticklabels(["%s\n%d pairs" % (l, n) for l, _, _, n in series])
	ax.set_xlim(XLIM[0] - 0.05, XLIM[1] + 0.22)
	ax.set_ylim(-0.6, len(series) - 0.05)
	ax.set_xlabel("shift toward the TF that donated the DNA-binding domain")
	ax.set_title("Transplanting the DBD moves the prediction with it",
		loc="left", color=INK)
	ax.xaxis.grid(True, zorder=0)
	ax.set_axisbelow(True)
	save(fig, t, out_dir, "fig3_swap", formats)
	return t


# ----------------------------------------------------------------- figure 4

def fig_vs_bpnet(out_dir, formats, run="k562_v2_crossfilm357_p4"):
	d, base = load_eval(run), load_eval("k562_v2_bpnet")
	ix = d.index[d["group"] == "train"].intersection(base.index)
	x = base.loc[ix, "peak_auprc"]
	y = d.loc[ix, "peak_auprc"]
	keep = x.notna() & y.notna()
	x, y = x[keep], y[keep]
	diff = y - x
	t = pandas.DataFrame({"experiment": ix[keep], "tf": d.loc[ix[keep], "tf"].values,
		"bpnet_peak_auprc": x.values, "bindtrack_peak_auprc": y.values,
		"diff": diff.values})

	fig, ax = plt.subplots(figsize=(4.0, 4.0))
	lo = min(x.min(), y.min()) - 0.03
	hi = max(x.max(), y.max()) + 0.03
	ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.0, zorder=2)
	ax.scatter(x, y, s=16, color=BLUE, alpha=0.6, linewidths=0, zorder=3)
	ax.set_xlim(lo, hi)
	ax.set_ylim(lo, hi)
	ax.set_aspect("equal")
	ax.set_xlabel("bpnet-lite trained on that TF alone")
	ax.set_ylabel("one protein-conditioned model")
	ax.set_title("Per-TF peak auPRC", loc="left", color=INK)
	ax.text(0.03, 0.97, "%d of %d TFs above the line\nmedian %+.3f, p = %.1g"
		% ((diff > 0).sum(), len(diff), diff.median(), st.wilcoxon(diff).pvalue),
		transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=INK)
	ax.grid(True, zorder=0)
	ax.set_axisbelow(True)
	save(fig, t, out_dir, "fig4_vs_bpnet", formats)
	return t


# ----------------------------------------------------------------- figure 5

ATTN = [("k562_v2_crossfilm357_p4", "full-length protein", False),
	("k562_v2_crossfilm357_p4_dbd", "DBD only", True)]


def fig_attention(out_dir, formats):
	rows, series = [], []
	for run, label, cropped in ATTN:
		f = "runs/%s/attention_spread.tsv" % run
		if not os.path.exists(f):
			print("skip fig5:", f, "missing")
			return None
		a = pandas.read_csv(f, sep="\t")
		per_tf = a.groupby("experiment")["dbd_mass"].mean().dropna()
		series.append((label, cropped, per_tf.values))
		rows.append({"run": run, "label": label, "dbd_cropped": cropped,
			"n_tf": len(per_tf), "median_dbd_mass": float(per_tf.median()),
			"q1": float(per_tf.quantile(0.25)),
			"q3": float(per_tf.quantile(0.75))})
	t = pandas.DataFrame(rows)

	fig, ax = plt.subplots(figsize=(4.6, 3.0))
	bins = numpy.linspace(0, 1, 31)
	for label, cropped, v in series:
		c = ORANGE if cropped else BLUE
		ax.hist(v, bins=bins, color=c, alpha=0.6, histtype="stepfilled",
			edgecolor=c, linewidth=1.2, zorder=3,
			label="%s (median %.2f)" % (label, numpy.median(v)))
	ax.set_xlabel("attention mass on DNA-binding-domain residues")
	ax.set_ylabel("TFs")
	ax.set_title("Cropping focuses the attention", loc="left", color=INK)
	ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.20))
	ax.yaxis.grid(True, zorder=0)
	ax.set_axisbelow(True)
	save(fig, t, out_dir, "fig5_attention", formats)
	return t


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--out-dir", default="docs/figures")
	p.add_argument("--formats", nargs="+", default=["png", "pdf"])
	p.add_argument("--cv-arch", default="combined")
	args = p.parse_args()

	os.makedirs(args.out_dir, exist_ok=True)
	style()
	fig_architecture(args.out_dir, args.formats)
	fig_generalization(args.out_dir, args.formats, args.cv_arch)
	fig_swap(args.out_dir, args.formats)
	fig_vs_bpnet(args.out_dir, args.formats)
	fig_attention(args.out_dir, args.formats)


if __name__ == "__main__":
	main()
