"""Poster figures.

    python scripts/plot_figures.py [--out-dir docs/figures] [--formats png pdf]

Each figure is written as <name>.png (300 dpi) and <name>.pdf, plus a
<name>.tsv with exactly the numbers that were plotted, so a caption can be
checked against the figure without rerunning anything.

Type, markers and rules are drawn at --font-scale times the sizes in style();
the default is set for a poster. The layouts here -- bar widths, headroom,
legend offsets -- are the ones that keep labels apart at that size, so changing
the scale is likely to need them adjusted with it.

Figures 1 and 4 compare against the per-TF bpnet-lite runs, which are too large
to track. Where runs/k562_v2_bpnet is absent both are redrawn from the .tsv
saved beside them, so the figures can be restyled anywhere the repo is checked
out; the other three are computed from the tracked eval tables.

  fig0_model          the architecture: DNA trunk, where the protein enters,
                      and the two output heads. A schematic, not measured.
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

BPNET = "k562_v2_bpnet"
TABLES = "docs/figures"   # sidecar tables, read when a run tree is absent

# Everything the eye has to resolve -- type, markers, rules -- is written at
# the sizes below and multiplied by this. A figure placed on a poster at about
# its own width needs roughly 2.0; see --font-scale.
FONT_SCALE = 1.0

METRICS = [("peak_auprc", "peak auPRC"),
	("count_pearson_peaks", "count r"),
	("profile_pearson_smooth", "profile r")]


def fs(points):
	"""A type or marker size in points, scaled for the output."""
	return points * FONT_SCALE


def area(points):
	"""A scatter size, which matplotlib takes as an area."""
	return points * FONT_SCALE ** 2


def style(scale=1.0):
	global FONT_SCALE
	FONT_SCALE = scale
	plt.rcParams.update({
		"figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
		"font.size": fs(9), "axes.titlesize": fs(10), "axes.labelsize": fs(9),
		"axes.edgecolor": INK2, "axes.linewidth": fs(0.8),
		"axes.labelcolor": INK, "text.color": INK,
		"xtick.color": INK2, "ytick.color": INK2,
		"xtick.labelsize": fs(8.5), "ytick.labelsize": fs(8.5),
		"xtick.major.size": fs(3.5), "ytick.major.size": fs(3.5),
		"xtick.major.width": fs(0.8), "ytick.major.width": fs(0.8),
		"axes.spines.top": False, "axes.spines.right": False,
		"grid.color": GRID, "grid.linewidth": fs(0.6),
		"legend.frameon": False, "legend.fontsize": fs(8.5),
		"figure.facecolor": "white", "axes.facecolor": "white"})


def have_run(run):
	return os.path.exists("runs/%s/eval_none.tsv" % run)


def table(name):
	"""The numbers a figure was last drawn from, from the <name>.tsv saved
	beside it. The per-TF bpnet-lite trees are gitignored, so the two figures
	that compare against them are redrawn from this where they are absent."""
	return pandas.read_csv(os.path.join(TABLES, name + ".tsv"), sep="\t")


def centre_title(fig, ax):
	"""Centre the axes title on the saved image rather than on the axes.

	Long row labels sit outside the axes on the left, so the two centres are
	some way apart. Measuring moves the title, which moves the image's edge,
	so this settles it in two passes."""
	for _ in range(2):
		fig.canvas.draw()
		r = fig.canvas.get_renderer()
		fb = fig.get_tightbbox(r)
		ab = ax.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted())
		ax.title.set_x((0.5 * (fb.x0 + fb.x1) - ab.x0) / ab.width)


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
			ha="center", va="bottom", fontsize=fs(8), color=INK)


# ----------------------------------------------------------------- figure 0

def _box(ax, x, y, w, h, text, fc="white", ec=None, lw=1.0, fontsize=7.5,
	weight="normal", color=None, pad=0.02):
	"""A rounded box with centred text, in the 0-100 schematic coordinates."""
	from matplotlib.patches import FancyBboxPatch
	ec = ec or INK2
	ax.add_patch(FancyBboxPatch((x, y), w, h,
		boxstyle="round,pad=%g,rounding_size=1.2" % pad, facecolor=fc,
		edgecolor=ec, linewidth=fs(lw), zorder=3,
		mutation_aspect=0.45))
	ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
		fontsize=fs(fontsize), color=color or INK, weight=weight,
		linespacing=1.35, zorder=4)


def _arrow(ax, x0, y0, x1, y1, color=None, lw=1.0, style="-|>"):
	from matplotlib.patches import FancyArrowPatch
	ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
		mutation_scale=fs(9), color=color or INK2, linewidth=fs(lw),
		shrinkA=0, shrinkB=0, zorder=2))


def fig_model(out_dir, formats):
	"""The architecture schematic: what goes in, where the protein enters, and
	what comes out. Nothing here is measured, so the sidecar table records the
	shapes the figure asserts, which is what a caption needs checking against.

	Unlike the data figures this one is drawn in fixed schematic coordinates,
	so its type has to keep a fixed ratio to its boxes: it is always drawn at
	scale 1 and enlarged as a whole, --font-scale notwithstanding."""
	global FONT_SCALE
	outer, FONT_SCALE = FONT_SCALE, 1.0
	try:
		return _fig_model(out_dir, formats)
	finally:
		FONT_SCALE = outer


def _fig_model(out_dir, formats):
	fig, ax = plt.subplots(figsize=(7.2, 3.0))
	ax.set_xlim(0, 100)
	ax.set_ylim(0, 100)
	ax.axis("off")

	# The three layers the protein reaches, and where their slabs sit. The
	# protein row is centred on the middle one so the fan-out is symmetric.
	FUSE = [3, 5, 7]
	x0, w, gap = 44.5, 2.9, 0.9
	centre = lambda i: x0 + i * (w + gap) + w / 2
	stack_end = x0 + 7 * (w + gap) + w
	bus_l, bus_r = centre(FUSE[0]), centre(FUSE[-1])
	bus_mid, bus_y = (bus_l + bus_r) / 2, 66.0

	# -- protein path, along the top, ending above the fusion fan-out
	_box(ax, 1, 74, 18, 15, "TF amino acid\nsequence", fc="#f4f8fe", ec=BLUE)
	_arrow(ax, 19.4, 81.5, 23.6, 81.5)
	_box(ax, 24, 74, 18, 15, "ESM-DBP\n(precomputed)", fc="#f4f8fe", ec=BLUE)
	_arrow(ax, 42.4, 81.5, 51.9, 81.5)
	# Centred on the fan-out below it, and wide enough for its longest line.
	_box(ax, bus_mid - 12.7, 74, 25.4, 15,
		"per-residue embeddings\n$T \\times 1{,}280$", fc="#f4f8fe", ec=BLUE)

	# -- the fan-out: one stub down to a bus, three drops into the trunk
	ax.plot([bus_mid, bus_mid], [74, bus_y], color=AQUA, lw=fs(1.1), zorder=2)
	ax.plot([bus_l, bus_r], [bus_y, bus_y], color=AQUA, lw=fs(1.1), zorder=2)
	for i in FUSE:
		_arrow(ax, centre(i), bus_y, centre(i), 41.8, color=AQUA, lw=1.1)
	ax.text(bus_l - 2.0, bus_y, "fusion\nblocks", ha="right", va="center",
		fontsize=fs(7.5), color=AQUA, weight="bold", linespacing=1.3)

	# -- DNA path, along the bottom
	_box(ax, 1, 26, 17, 15, "one-hot DNA\n$4 \\times 2{,}114$ bp",
		fc="#fdf4ee", ec=ORANGE)
	_arrow(ax, 18.4, 33.5, 22.6, 33.5)
	_box(ax, 23, 26, 17, 15, "iconv\n$k{=}21$, 64 filters", fc="#fdf4ee",
		ec=ORANGE)
	_arrow(ax, 40.4, 33.5, 43.6, 33.5)
	for i in range(8):
		fused = i in FUSE
		_box(ax, x0 + i * (w + gap), 26, w, 15, "",
			fc=AQUA if fused else "#eef1f4", ec=AQUA if fused else INK2,
			lw=0.8, pad=0.01)
		ax.text(centre(i), 33.5, "L%d" % i, ha="center", va="center",
			fontsize=fs(6.5), color="white" if fused else INK2, zorder=5)
	ax.text((x0 + stack_end) / 2, 22.5,
		"8 dilated residual layers, $d = 2 \\ldots 256$",
		ha="center", va="top", fontsize=fs(7), color=INK2)

	# -- heads
	_arrow(ax, stack_end + 0.4, 33.5, stack_end + 3.6, 40.0)
	_arrow(ax, stack_end + 0.4, 33.5, stack_end + 3.6, 27.0)
	_box(ax, stack_end + 4, 38, 21, 11,
		"profile head\n$2 \\times 1{,}000$ bp", fc="#fdf4ee", ec=ORANGE,
		fontsize=7)
	_box(ax, stack_end + 4, 21, 21, 11, "count head\nscalar", fc="#fdf4ee",
		ec=ORANGE, fontsize=7)

	# -- what a fusion block does, stated once
	ax.plot([4, 96], [13.5, 13.5], color=GRID, lw=fs(0.8), zorder=1)
	ax.text(50, 7.5,
		"fusion block (hybrid): each DNA position attends over the residues, "
		"giving a per-position scale and shift   "
		"$h \\leftarrow h\\,(1+\\gamma_{\\mathrm{pos}}) + "
		"\\beta_{\\mathrm{pos}}$",
		ha="center", va="center", fontsize=fs(7), color=INK)

	t = pandas.DataFrame([
		{"component": "DNA input", "shape": "4 x 2114"},
		{"component": "initial conv", "shape": "k=21, 64 filters"},
		{"component": "dilated residual layers", "shape": "8, d=2..256"},
		{"component": "fusion blocks after layers", "shape": "3, 5, 7"},
		{"component": "protein embeddings", "shape": "T x 1280 (ESM-DBP)"},
		{"component": "profile output", "shape": "2 x 1000"},
		{"component": "count output", "shape": "1"}])
	save(fig, t, out_dir, "fig0_model", formats)
	return t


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
	if have_run(BPNET):
		base = load_eval(BPNET)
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
		# The reference is the same 166 TFs the bars are medians over, so the
		# line and the bars are comparable.
		d = load_eval("k562_v2_film")
		ref_ix = d.index[d["group"] == "train"].intersection(base.index)
		ref = base.loc[ref_ix, "peak_auprc"].median()
	else:
		t = table("fig1_architecture")
		# figure 4's table is the same 166 TFs scored by the same baseline.
		ref = table("fig4_vs_bpnet")["bpnet_peak_auprc"].median()

	# A dot plot, not bars: the interesting range is 0.64-0.78, and position
	# encoding reads honestly on an axis that does not start at zero.
	fig, ax = plt.subplots(figsize=(6.6, 4.0))
	y = numpy.arange(len(t))[::-1]
	cropped = ["DBD" in l for l in t.label]
	lo = t.peak_auprc.min() - 0.02
	hi = max(t.peak_auprc.max(), ref) + 0.008
	# The values read as a column clear of the data, so that none of them
	# lands on the reference rule, which three of the dots sit against.
	for yi, v, c in zip(y, t.peak_auprc, cropped):
		ax.plot([lo, v], [yi, yi], color=GRID, lw=fs(0.8), zorder=2)
		ax.plot(v, yi, "o", ms=fs(8), color=ORANGE if c else BLUE,
			markeredgecolor="white", markeredgewidth=fs(1.2), zorder=4)
		ax.text(hi + 0.006, yi, "%.3f" % v, va="center", ha="left",
			fontsize=fs(8), color=INK)
	ax.axvline(ref, color=INK2, lw=fs(1.0), zorder=3)
	top = len(t) - 0.3 + 1.15   # the rule's caption goes above the rows
	ax.text(ref - 0.003, top, "166 individually trained\nmodels (%.3f)" % ref,
		ha="right", va="top", fontsize=fs(8), color=INK2, linespacing=1.3)
	handles = [plt.Line2D([], [], ls="", marker="o", ms=fs(8), color=BLUE,
			label="full-length protein"),
		plt.Line2D([], [], ls="", marker="o", ms=fs(8), color=ORANGE,
			label="DNA-binding domain only")]
	ax.legend(handles=handles, loc="upper center", ncol=2,
		bbox_to_anchor=(0.5, -0.22), handletextpad=0.4, columnspacing=2.0)
	ax.set_yticks(y)
	ax.set_yticklabels(t.label)
	ax.set_xlim(lo, hi + 0.040)
	ax.set_ylim(-0.7, top + 0.05)
	ax.set_xlabel("median peak auPRC, held-out chromosomes (166 training TFs)")
	ax.set_title("Protein conditioning closes the gap to per-TF models",
		color=INK)
	centre_title(fig, ax)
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

	# Horizontal bars: the value and its p-value then sit in clear space to the
	# right of each bar, on one line. Stacked vertically the same two labels
	# are wider than the bar they caption and crowd their neighbours.
	fig, ax = plt.subplots(figsize=(7.4, 4.2))
	span = t.ci_hi.max()
	centres = (len(METRICS) - 1 - numpy.arange(len(METRICS))) * 2.5
	for i, (key, label, color) in enumerate(groups):
		sub = t[t.group == key].set_index("metric").reindex([m for m, _ in METRICS])
		y = centres + (0.5 - i) * 1.1
		ax.barh(y, sub["median"], height=0.95, color=color,
			label="%s (n=%d)" % (label, int(sub.n_tf.iloc[0])), zorder=3)
		ax.errorbar(sub["median"], y,
			xerr=[sub["median"] - sub.ci_lo, sub.ci_hi - sub["median"]],
			fmt="none", ecolor=INK, elinewidth=fs(1.1), capsize=fs(3), zorder=4)
		# Clear of the whole interval, so a label never sits on a cap.
		for yi, v, hi, p in zip(y, sub["median"], sub.ci_hi, sub.p):
			star = "p < 0.001" if p < 0.001 else ("p = %.3f" % p)
			ax.text(hi + span * 0.04, yi, "%+.3f   %s" % (v, star),
				ha="left", va="center", fontsize=fs(8), color=INK)
	ax.axvline(0, color=INK2, lw=fs(0.9))
	ax.set_yticks(centres)
	ax.set_yticklabels([l for _, l in METRICS])
	ax.set_xlabel("gain over nearest relative's protein")
	ax.set_xlim(min(0.0, t.ci_lo.min()) - span * 0.05, span * 2.05)
	ax.set_ylim(centres.min() - 1.3, centres.max() + 1.3)
	ax.set_title("Own protein beats a look-alike, most where it must",
		loc="left", color=INK)
	ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.16),
		handletextpad=0.4, columnspacing=2.0)
	ax.spines["left"].set_visible(False)
	ax.tick_params(axis="y", length=0)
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

	# Tall enough that the two-line row labels clear each other once the
	# headroom below is added, at --font-scale 2.
	fig, ax = plt.subplots(figsize=(6.4, 4.4))
	rng = numpy.random.default_rng(0)
	for i, (label, cropped, v, n_pairs) in enumerate(series):
		color = ORANGE if cropped else BLUE
		ax.scatter(v, i + rng.uniform(-0.16, 0.16, len(v)), s=area(12),
			color=color, alpha=0.5, linewidths=0, zorder=3)
		med = numpy.median(v)
		ax.plot([med, med], [i - 0.28, i + 0.28], color=INK, lw=fs(2.2), zorder=5)
		ax.text(XLIM[1] + 0.06, i, "%.2f" % med, va="center", ha="left",
			fontsize=fs(9), color=INK)
	ax.axvline(0, color=INK2, lw=fs(0.9))
	ax.axvline(1, color=INK2, lw=fs(0.9))
	# Above the rows, not among them: at --font-scale 2 these two labels are a
	# row deep and would otherwise sit on the top row's points.
	top = len(series) + 1.45
	ax.text(-0.02, top, "ignores\nthe swap", fontsize=fs(8),
		color=INK2, ha="right", va="top", linespacing=1.3)
	ax.text(1.02, top, "follows the\nswapped DBD", fontsize=fs(8),
		color=INK2, ha="left", va="top", linespacing=1.3)
	ax.set_yticks(range(len(series)))
	ax.set_yticklabels(["%s\n%d pairs" % (l, n) for l, _, _, n in series])
	ax.set_xlim(XLIM[0] - 0.05, XLIM[1] + 0.30)
	ax.set_ylim(-0.6, top + 0.05)
	ax.set_xlabel("shift toward the TF that donated the DNA-binding domain")
	ax.set_title("Transplanting the DBD moves the prediction with it",
		loc="left", color=INK)
	ax.set_axisbelow(True)
	save(fig, t, out_dir, "fig3_swap", formats)
	return t


# ----------------------------------------------------------------- figure 4

def fig_vs_bpnet(out_dir, formats, run="k562_v2_crossfilm357_p4"):
	if have_run(BPNET):
		d, base = load_eval(run), load_eval(BPNET)
		ix = d.index[d["group"] == "train"].intersection(base.index)
		x = base.loc[ix, "peak_auprc"]
		y = d.loc[ix, "peak_auprc"]
		keep = x.notna() & y.notna()
		x, y = x[keep], y[keep]
		t = pandas.DataFrame({"experiment": ix[keep],
			"tf": d.loc[ix[keep], "tf"].values,
			"bpnet_peak_auprc": x.values, "bindtrack_peak_auprc": y.values,
			"diff": (y - x).values})
	else:
		t = table("fig4_vs_bpnet")
	x, y, diff = t.bpnet_peak_auprc, t.bindtrack_peak_auprc, t["diff"]

	fig, ax = plt.subplots(figsize=(4.0, 4.0))
	lo = min(x.min(), y.min()) - 0.03
	hi = max(x.max(), y.max()) + 0.03
	ax.plot([lo, hi], [lo, hi], color=INK2, lw=fs(1.0), zorder=2)
	ax.scatter(x, y, s=area(16), color=BLUE, alpha=0.6, linewidths=0, zorder=3)
	ax.set_xlim(lo, hi)
	ax.set_ylim(lo, hi)
	ax.set_aspect("equal")
	ax.set_xlabel("bpnet-lite trained on that TF alone")
	ax.set_ylabel("one protein-conditioned model")
	# The cloud fills the square corner to corner, so the count goes above the
	# axes rather than into it; the title is padded clear of those two lines.
	ax.set_title("Per-TF peak auPRC", loc="left", color=INK, pad=fs(27))
	ax.text(0.0, 1.015, "%d of %d TFs above the line\nmedian %+.3f, p = %.1g"
		% ((diff > 0).sum(), len(diff), diff.median(), st.wilcoxon(diff).pvalue),
		transform=ax.transAxes, va="bottom", ha="left", fontsize=fs(8.5),
		color=INK, linespacing=1.3)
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
			edgecolor=c, linewidth=fs(1.2), zorder=3,
			label="%s (median %.2f)" % (label, numpy.median(v)))
	ax.set_xlabel("attention mass on DNA-binding-domain residues")
	ax.set_ylabel("TFs")
	ax.set_title("Cropping focuses the attention", loc="left", color=INK)
	# Clear of the axis label, which is two lines deep at --font-scale 2.
	ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.34))
	ax.set_axisbelow(True)
	save(fig, t, out_dir, "fig5_attention", formats)
	return t


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--out-dir", default="docs/figures")
	p.add_argument("--formats", nargs="+", default=["png", "pdf"])
	p.add_argument("--cv-arch", default="combined")
	p.add_argument("--font-scale", type=float, default=2.0,
		help="multiply every type, marker and rule size. The default is set "
			"for a poster, where a figure is read from a few feet away; pass "
			"1 for a figure placed at its own size in a document.")
	args = p.parse_args()

	os.makedirs(args.out_dir, exist_ok=True)
	style(args.font_scale)
	fig_model(args.out_dir, args.formats)
	fig_architecture(args.out_dir, args.formats)
	fig_generalization(args.out_dir, args.formats, args.cv_arch)
	fig_swap(args.out_dir, args.formats)
	fig_vs_bpnet(args.out_dir, args.formats)
	fig_attention(args.out_dir, args.formats)


if __name__ == "__main__":
	main()
