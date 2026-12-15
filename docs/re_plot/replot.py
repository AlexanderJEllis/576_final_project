#!/usr/bin/env python3
"""Redraw the three Results figures using the saved evaluation tables.

No model, training data, network connection, or inference is needed.
Input snapshots are verified against source_manifest.json before plotting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
BLUE = "#356BA2"
ORANGE = "#C46B32"
INK = "#25374B"
MUTED = "#697688"
RULE = "#CCD3DB"
STEMS = (
    "fig3_shared_vs_individual",
    "fig4_protein_substitution",
    "fig5_domain_swap",
)
METRICS = (
    ("peak_auprc", "Peak detection (auPRC)"),
    ("count_pearson_peaks", "Count correlation"),
    ("profile_pearson_smooth", "Profile correlation"),
)
VARIANTS = (
    ("k562_v2_film", "FiLM", False, 3.12),
    ("k562_v2_film_dbd", "FiLM", True, 2.48),
    ("k562_v2_crossfilm357_p4", "Hybrid", False, 1.12),
    ("k562_v2_crossfilm357_p4_dbd", "Hybrid", True, 0.48),
)


def read_table(name: str) -> list[dict[str, str]]:
    with (ROOT / "data" / name).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs() -> dict:
    manifest = json.loads((ROOT / "source_manifest.json").read_text())
    for item in manifest["files"]:
        path = ROOT / item["snapshot"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Input snapshot has changed: {path}")
    return manifest


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "axes.labelpad": 10,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.fontsize": 10.5,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "bindtrack-results-replot-v1",
    })


def figure() -> tuple[plt.Figure, plt.Axes]:
    # Matching page size and title placement make the separate figures a set.
    fig, ax = plt.subplots(figsize=(6.3, 5.2))
    return fig, ax


SHOW_TITLES = True


def title(fig: plt.Figure, value: str) -> None:
    # A paper numbers and names its figures in the caption, so the title drawn
    # into the artwork is redundant there and is dropped with --no-titles. The
    # space it occupied is left alone: the legends of two of the three figures
    # sit in the same band, so reclaiming it would move them.
    if not SHOW_TITLES:
        return
    fig.text(0.075, 0.946, value, fontsize=15, fontweight="bold", va="top")


def save(fig: plt.Figure, stem: str, outdir: Path, formats: list[str], dpi: int) -> None:
    for fmt in formats:
        metadata = {"Creator": "BindTrack Results replot"}
        if fmt == "pdf":
            metadata.update({"CreationDate": None, "ModDate": None})
        elif fmt == "svg":
            metadata = {"Creator": "BindTrack Results replot", "Date": None}
        fig.savefig(outdir / f"{stem}.{fmt}", dpi=dpi, metadata=metadata)
    plt.close(fig)


def scatter_plot(outdir: Path, formats: list[str], dpi: int) -> dict:
    rows = read_table("fig4_vs_bpnet.tsv")
    x = np.array([float(r["bpnet_peak_auprc"]) for r in rows])
    y = np.array([float(r["bindtrack_peak_auprc"]) for r in rows])
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite model comparison score")
    if not ((0 <= x).all() and (x <= 1).all() and (0 <= y).all() and (y <= 1).all()):
        raise ValueError("auPRC must fall within [0, 1]")
    if not np.allclose(y - x, [float(r["diff"]) for r in rows], atol=1e-12):
        raise ValueError("Paired differences do not match the source table")
    lower = np.floor(min(x.min(), y.min()) * 5) / 5
    fig, ax = figure()
    title(fig, "Shared vs. individual models")
    fig.subplots_adjust(left=0.18, right=0.91, bottom=0.17, top=0.84)
    ax.plot([lower, 1], [lower, 1], color="#ABB5C1", lw=1.15,
            linestyle=(0, (4, 4)), zorder=1)
    ax.scatter(x, y, s=31, color=BLUE, alpha=0.73, edgecolors="white",
               linewidths=0.45, zorder=3)
    ax.set(xlim=(lower, 1), ylim=(lower, 1),
           xlabel="Individual models (peak auPRC)",
           ylabel="BindTrack (peak auPRC)")
    ticks = np.arange(lower, 1.001, 0.2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(pad=6)
    save(fig, STEMS[0], outdir, formats, dpi)
    write_table(outdir / "plotted_data" / "shared_vs_individual.tsv", rows)
    return {"points": len(rows), "axis_limits": [float(lower), 1],
            "identical_axis_scales": True, "no_points_removed": True}


def substitution_plot(outdir: Path, formats: list[str], dpi: int) -> dict:
    rows = read_table("fig2_generalization.tsv")
    raw = read_table("cv_per_tf.tsv")
    lookup = {(r["group"], r["metric"]): r for r in rows}
    plotted = []
    fig, ax = figure()
    title(fig, "Protein substitution")
    fig.subplots_adjust(left=0.355, right=0.95, bottom=0.17, top=0.72)
    legend = []
    for group, label, color, marker, offset in (
        ("novel", "Unseen family", ORANGE, "o", 0.14),
        ("seen", "Seen family", BLUE, "D", -0.14),
    ):
        for i, (metric, metric_label) in enumerate(METRICS):
            r = lookup[(group, metric)]
            med, lo, hi = [float(r[k]) for k in ("median", "ci_lo", "ci_hi")]
            selected = [q for q in raw if q["group"] == group]
            diffs = np.array([float(q[metric]) - float(q[metric + "_nearest"])
                              for q in selected])
            if len(selected) != int(r["n_tf"]) or not np.isclose(np.median(diffs), med, atol=1e-12):
                raise ValueError(f"Source summary and per-protein data differ: {group}/{metric}")
            if not (np.isfinite([med, lo, hi]).all() and lo <= med <= hi):
                raise ValueError(f"Invalid confidence interval: {group}/{metric}")
            y = 2 - i + offset
            ax.errorbar(med, y, xerr=[[med - lo], [hi - med]], fmt=marker,
                        markersize=8, markerfacecolor=color, markeredgecolor="white",
                        markeredgewidth=0.9, ecolor=color, elinewidth=2.2,
                        capsize=4, capthick=1.3, zorder=3)
            plotted.append({"group": group, "group_label": label, "metric": metric,
                            "metric_label": metric_label, "median_loss": med,
                            "ci_lo": lo, "ci_hi": hi, "n_tf": int(r["n_tf"])})
        legend.append(Line2D([], [], color=color, marker=marker, markersize=7,
                             linewidth=1.8, label=label))
    ax.axvline(0, color="#A5AFBC", lw=1, linestyle=(0, (3, 3)), zorder=1)
    ax.set(xlim=(-0.012, 0.125), ylim=(-0.53, 2.53),
           xlabel="Score lost after substitution")
    ax.set_yticks([2, 1, 0], labels=[label for _, label in METRICS])
    ax.set_xticks([0, 0.04, 0.08, 0.12])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=12, labelcolor=INK)
    ax.tick_params(axis="x", pad=6)
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.075, 0.86),
               ncol=2, columnspacing=1.8, handlelength=1.7, handletextpad=0.6,
               borderaxespad=0)
    save(fig, STEMS[1], outdir, formats, dpi)
    write_table(outdir / "plotted_data" / "protein_substitution.tsv", plotted)
    return {"groups": {"unseen_family": 54, "seen_family": 46},
            "median_source_verified_against_per_protein_data": True,
            "intervals": "95% family-bootstrap intervals, unchanged from source",
            "effect": "correct protein score minus nearest-training-protein score",
            "completed_cv_folds": 2, "planned_cv_folds": 5,
            "axis_limits": [-0.012, 0.125]}


def swap_plot(outdir: Path, formats: list[str], dpi: int) -> dict:
    summaries = {r["run"]: r for r in read_table("fig3_swap.tsv")}
    plotted = []
    checked = []
    fig, ax = figure()
    title(fig, "Domain swaps")
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.17, top=0.68)
    rng = np.random.default_rng(576)
    for run, architecture, cropped, y in VARIANTS:
        rows = read_table(run + "_swap.tsv")
        selected = [r for r in rows if abs(float(r["gap"])) >= 0.1]
        values = []
        input_label = "Binding region + flanks" if cropped else "Full protein"
        for direction in ("AB", "BA"):
            for r in selected:
                value = float(r["shift_" + direction])
                if not np.isfinite(value):
                    continue
                values.append(value)
                plotted.append({"run": run, "architecture": architecture,
                                "protein_input": input_label, "tf_a": r["tf_a"],
                                "tf_b": r["tf_b"], "direction": direction,
                                "gap": float(r["gap"]), "shift": value})
        values = np.asarray(values)
        original = summaries[run]
        if not (len(values) == int(original["n_swaps"])
                and len(selected) == int(original["n_pairs_used"])
                and np.isclose(np.median(values), float(original["median_shift"]), atol=1e-12)):
            raise ValueError(f"Swap selection or median differs from original: {run}")
        color, marker = (ORANGE, "D") if cropped else (BLUE, "o")
        jitter = rng.uniform(-0.16, 0.16, len(values))
        ax.scatter(values, y + jitter, s=27, color=color, marker=marker, alpha=0.7,
                   edgecolors="white", linewidths=0.4, zorder=3)
        median = float(np.median(values))
        # An unlabeled median tick summarizes each strip without numerical text.
        ax.plot([median, median], [y - 0.23, y + 0.23], color="white", lw=4,
                solid_capstyle="round", zorder=4)
        ax.plot([median, median], [y - 0.23, y + 0.23], color=INK, lw=1.7,
                solid_capstyle="round", zorder=5)
        checked.append({"run": run, "pairs": len(selected), "points": len(values),
                        "median": median, "min": float(values.min()),
                        "max": float(values.max())})
    for x in (0, 1):
        ax.axvline(x, color="#BBC4CE", lw=1, linestyle=(0, (3, 3)), zorder=1)
    ax.axhline(1.8, color="#EBEEF2", lw=0.8, zorder=0)
    vmin, vmax = min(p["shift"] for p in plotted), max(p["shift"] for p in plotted)
    pad = (vmax - vmin) * 0.08
    limits = [vmin - pad, vmax + pad]
    ax.set(xlim=limits, ylim=(-0.05, 3.65), xlabel="Shift toward domain donor")
    ax.set_yticks([2.8, 0.8], labels=["FiLM", "Hybrid"])
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=14, labelcolor=INK)
    ax.tick_params(axis="x", pad=6)
    reference = ax.secondary_xaxis("top")
    reference.set_xticks([0, 1], labels=["Original protein", "Domain donor"])
    reference.spines["top"].set_visible(False)
    reference.tick_params(length=0, pad=10, labelsize=9.5, labelcolor=MUTED)
    handles = [
        Line2D([], [], linestyle="none", marker="o", color=BLUE, markersize=7,
               label="Full protein"),
        Line2D([], [], linestyle="none", marker="D", color=ORANGE, markersize=6.5,
               label="Binding region + flanks"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.86),
               ncol=2, columnspacing=1.5, handlelength=1.1, handletextpad=0.5,
               borderaxespad=0)
    save(fig, STEMS[2], outdir, formats, dpi)
    write_table(outdir / "plotted_data" / "domain_swap.tsv", plotted)
    return {"variants": checked, "pair_filter": "abs(gap) >= 0.1",
            "points_clipped": False, "axis_limits": limits,
            "jitter_seed": 576, "vertical_tick": "median"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT)
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"],
                        default=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-titles", action="store_true",
                        help="Omit the title drawn into each figure, for use where a "
                             "caption already names it, such as the LaTeX report")
    parser.add_argument("--overwrite", action="store_true",
                        help="Explicitly replace previously rendered files in --outdir")
    args = parser.parse_args()
    global SHOW_TITLES
    SHOW_TITLES = not args.no_titles
    manifest = verify_inputs()
    outdir = args.outdir.resolve()
    outputs = [outdir / f"{stem}.{fmt}" for stem in STEMS for fmt in args.formats]
    outputs += [outdir / "plot_metadata.json"]
    outputs += [outdir / "plotted_data" / f"{name}.tsv" for name in (
        "shared_vs_individual", "protein_substitution", "domain_swap")]
    conflicts = [str(p) for p in outputs if p.exists()]
    if conflicts and not args.overwrite:
        parser.error("Existing outputs would be replaced. Use a new --outdir, or explicitly "
                     "pass --overwrite:\n" + "\n".join(conflicts))
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "plotted_data").mkdir(exist_ok=True)
    style()
    metadata = {
        "source_revision": manifest["revision"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "textual_statistical_annotations": False,
        "figure_titles": SHOW_TITLES,
        "formats": args.formats, "png_dpi": args.dpi,
        STEMS[0]: scatter_plot(outdir, args.formats, args.dpi),
        STEMS[1]: substitution_plot(outdir, args.formats, args.dpi),
        STEMS[2]: swap_plot(outdir, args.formats, args.dpi),
    }
    (outdir / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(STEMS)} figures ({', '.join(args.formats)}) to {outdir}")
    print("Validated source hashes, paired scores, substitution medians, and all swap selections.")


if __name__ == "__main__":
    main()
