"""In-silico motif implant: does a protein's predicted binding follow a motif?

    python scripts/implant_test.py --run runs/k562_v2_crossfilm357_p4 \
        --motif TGASTCA --proteins P17275,O60381,CHIM_CXXC5_HBP1 \
        [--n-backgrounds 500]

A motif is planted in the middle of the output window of many real background
regions, and the model is asked to predict the same regions with and without
it, for each protein in turn. The response of protein p is

    response(p) = prediction(background + motif, p)
                - prediction(background + shuffled motif, p)

paired over backgrounds. Two predictions are summarised:

  d_logcount   predicted log total count, motif minus shuffled
  d_focus      share of the predicted profile falling within --flank bp of the
               implant, motif minus shuffled. This says the model put signal
               *at the motif*, not merely more signal in the window.

A positive response on its own proves little: the DNA trunk alone has learned
what a bound site looks like, so a strong motif can raise the prediction for
every protein. The result to report is the contrast between proteins -- a
protein whose DNA-binding domain matches the motif should respond more than
one that does not. Pass the matching protein, a mismatched one and (for a
chimera) both parents in --proteins, and compare the rows.

Controls:

  * The comparison is against the same motif with its bases shuffled, not
    against no insert, so length and base composition are matched exactly and
    only the arrangement differs. --n-shuffles averages over several shuffles.
  * Backgrounds are real genomic windows (the run's GC-matched negatives by
    default), so the sequence around the implant is in distribution. Random
    DNA is not: the model never saw any.
  * The control tracks are held at a flat --control-level in both arms, so
    whatever they contribute cancels in the difference. Absolute predicted
    counts from this script are therefore not on the ENCODE scale; only the
    differences are meaningful.

Proteins named in --proteins that the run was not trained with are appended to
the bank; each needs its <id>.pt in the run's embedding_dir (bindtrack.embed).
If the run used protein_region: dbd, a new protein also needs a row in the
run's dbd_table, or it alone will be fed whole while the rest are cropped.

Writes <run>/implant_<tag>.tsv (per-protein summary) and, with --per-background,
<run>/implant_<tag>_raw.tsv (one row per background, protein and arm).
"""

import argparse
import os

import numpy
import pandas
import torch
from scipy.stats import wilcoxon

from bindtrack.engine import autocast
from bindtrack.genome import Genome
from bindtrack.train import build_bank, load_run

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT",
	"S": "CG", "W": "AT", "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
	"H": "ACT", "V": "ACG", "N": "ACGT"}
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R",
	"S": "S", "W": "W", "K": "M", "M": "K", "B": "V", "D": "H", "V": "B",
	"H": "D", "N": "N"}


def revcomp(motif):
	return "".join(COMPLEMENT[c] for c in reversed(motif))


def draw_motif(motif, rng):
	"""One concrete sequence from a IUPAC consensus. Drawing afresh for every
	background averages over the degenerate positions instead of fixing an
	arbitrary base at each."""
	return [IUPAC[c][rng.integers(len(IUPAC[c]))] for c in motif]


def one_hot(bases):
	x = numpy.zeros((4, len(bases)), dtype=numpy.float32)
	for i, b in enumerate(bases):
		x["ACGT".index(b), i] = 1.0
	return x


def backgrounds(bed, genome, in_window, n, rng, chroms=None):
	"""n one-hot windows centred on the regions of a 3-column BED. Windows
	containing any N are dropped, since an all-zero column is not background
	the model can respond to."""
	b = pandas.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2],
		names=["chrom", "start", "end"], dtype={0: str})
	if chroms:
		b = b[b.chrom.isin(set(chroms))]
	if not len(b):
		raise ValueError("no background regions on {}".format(chroms))
	order = rng.permutation(len(b))
	out, used = [], []
	for i in order:
		r = b.iloc[i]
		centre = (int(r.start) + int(r.end)) // 2
		start = centre - in_window // 2
		X = genome.one_hot(r.chrom, start, start + in_window)
		if X.sum() < in_window:  # an N, or past the end of the chromosome
			continue
		out.append(X)
		used.append((r.chrom, start))
		if len(out) == n:
			break
	if len(out) < n:
		print("warning: only {} usable backgrounds of {} asked for"
			.format(len(out), n))
	return numpy.stack(out), used


@torch.no_grad()
def predict(model, bank, X, protein_idx, device, dtype, control_level,
	use_controls, batch_size):
	"""(log counts, profile probabilities per position) for one protein."""
	counts, focus = [], []
	for i in range(0, len(X), batch_size):
		xb = torch.from_numpy(X[i:i+batch_size]).to(device)
		ctl = None
		if use_controls:
			ctl = torch.full((len(xb), 2, xb.shape[2]), float(control_level),
				device=device)
		P, P_mask = bank(torch.full((len(xb),), protein_idx, dtype=torch.long,
			device=device))
		with autocast(device, dtype):
			logits, logcounts = model(xb, ctl, P, P_mask)
		logits, logcounts = logits.float(), logcounts.float()
		# BPNet's profile head is one multinomial over (strand, position);
		# normalise the same way, then add the two strands per position.
		p = torch.softmax(logits.reshape(len(logits), -1), dim=-1)
		focus.append(p.reshape(logits.shape).sum(1).cpu().numpy())
		counts.append(logcounts[:, 0].cpu().numpy())
	return numpy.concatenate(counts), numpy.concatenate(focus)


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--run", required=True)
	p.add_argument("--which", default="best")
	p.add_argument("--motif", required=True,
		help="consensus sequence, IUPAC codes allowed (e.g. TGASTCA)")
	p.add_argument("--proteins", required=True,
		help="comma-separated ids to score; the first is taken as the one the "
			"motif is expected to match, and the rest as controls")
	p.add_argument("--backgrounds", default=None,
		help="3-column BED; default is the run's background_negatives")
	p.add_argument("--n-backgrounds", type=int, default=500)
	p.add_argument("--background-chroms", default=None,
		help="comma-separated; default is the run's test chromosomes, so the "
			"backgrounds are ones the model was not trained on")
	p.add_argument("--insert-at", type=int, default=None,
		help="position in the output window to centre the implant on; "
			"default the middle")
	p.add_argument("--flank", type=int, default=50,
		help="half-width of the window d_focus sums over")
	p.add_argument("--n-shuffles", type=int, default=3,
		help="shuffled-motif controls averaged per background")
	p.add_argument("--revcomp", action="store_true",
		help="implant the reverse complement; the response should match, since "
			"the model was trained with reverse-complement augmentation")
	p.add_argument("--dbd-table", default=None,
		help="override the run's dbd_table; needed for a DBD-cropped run "
			"scored with chimeras (metadata/chimeras/protein_dbd.tsv)")
	p.add_argument("--control-level", type=float, default=0.0)
	p.add_argument("--batch-size", type=int, default=64)
	p.add_argument("--tag", default=None, help="suffix for the output files")
	p.add_argument("--per-background", action="store_true",
		help="also write the per-background values")
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	args = p.parse_args()

	torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
	rng = numpy.random.default_rng(args.seed)
	motif = (revcomp(args.motif) if args.revcomp else args.motif).upper()
	bad = set(motif) - set(IUPAC)
	if bad:
		raise ValueError("not IUPAC codes: {}".format(sorted(bad)))

	model, _, cfg, meta = load_run(args.run, args.which, args.device)
	d = cfg["data"]
	if args.dbd_table:
		d["dbd_table"] = args.dbd_table
	requested = [q.strip() for q in args.proteins.split(",") if q.strip()]
	proteins = list(meta["proteins"])
	for q in requested:
		if q not in proteins:
			proteins.append(q)
	if d["protein_region"] == "dbd":
		known = set(pandas.read_csv(d["dbd_table"], sep="\t",
			keep_default_na=False).accession)
		missing = [q for q in requested if q not in known]
		if missing:
			print("warning: {} not in {}; they will be fed whole while the rest "
				"are DBD-cropped".format(missing, d["dbd_table"]))
	bank = build_bank(cfg, proteins).to(args.device).eval()
	pid = {q: i for i, q in enumerate(proteins)}

	in_window, out_window = d["in_window"], d["out_window"]
	trim = (in_window - out_window) // 2
	at = out_window // 2 if args.insert_at is None else args.insert_at
	start = trim + at - len(motif) // 2          # input coordinates
	if start < 0 or start + len(motif) > in_window:
		raise ValueError("implant falls outside the input window")
	lo, hi = max(at - args.flank, 0), min(at + args.flank + 1, out_window)

	bed = args.backgrounds or d["background_negatives"]
	if not bed:
		raise ValueError("the run has no background_negatives; pass --backgrounds")
	chroms = args.background_chroms.split(",") if args.background_chroms \
		else d["test_chroms"]
	X0, used = backgrounds(bed, Genome(d["genome_dir"]), in_window,
		args.n_backgrounds, rng, chroms)
	n = len(X0)
	print("{} backgrounds from {}; implanting {} ({} bp) at output position {}"
		.format(n, ",".join(chroms), motif, len(motif), at))

	# One concrete motif per background, and --n-shuffles rearrangements of
	# that same draw, so the two arms differ only in the order of the bases.
	X_motif = X0.copy()
	X_shuf = [X0.copy() for _ in range(args.n_shuffles)]
	for i in range(n):
		drawn = draw_motif(motif, rng)
		X_motif[i, :, start:start+len(motif)] = one_hot(drawn)
		for s in range(args.n_shuffles):
			X_shuf[s][i, :, start:start+len(motif)] = one_hot(
				list(rng.permutation(drawn)))

	rows, raw = [], []
	for q in requested:
		k = pid[q]
		call = lambda X: predict(model, bank, X, k, args.device,
			cfg["train"]["dtype"], args.control_level, meta["use_controls"],
			args.batch_size)
		c_m, f_m = call(X_motif)
		cs, fs = zip(*(call(X) for X in X_shuf))
		c_s, f_s = numpy.mean(cs, 0), numpy.mean(fs, 0)
		d_count = c_m - c_s
		d_focus = f_m[:, lo:hi].sum(1) - f_s[:, lo:hi].sum(1)
		pval = lambda v: float(wilcoxon(v).pvalue) if numpy.any(v != 0) \
			else float("nan")
		rows.append({"protein": q,
			"d_logcount": float(numpy.median(d_count)),
			"d_logcount_q1": float(numpy.percentile(d_count, 25)),
			"d_logcount_q3": float(numpy.percentile(d_count, 75)),
			"d_logcount_p": pval(d_count),
			"d_focus": float(numpy.median(d_focus)),
			"d_focus_q1": float(numpy.percentile(d_focus, 25)),
			"d_focus_q3": float(numpy.percentile(d_focus, 75)),
			"d_focus_p": pval(d_focus),
			"focus_motif": float(numpy.median(f_m[:, lo:hi].sum(1))),
			"focus_shuffled": float(numpy.median(f_s[:, lo:hi].sum(1))),
			"n": n})
		print("{:<24} d_logcount {:+.4f} (p={:.2g})   d_focus {:+.5f} (p={:.2g})"
			.format(q, rows[-1]["d_logcount"], rows[-1]["d_logcount_p"],
			rows[-1]["d_focus"], rows[-1]["d_focus_p"]), flush=True)
		if args.per_background:
			for i in range(n):
				raw.append({"protein": q, "chrom": used[i][0],
					"start": used[i][1], "d_logcount": float(d_count[i]),
					"d_focus": float(d_focus[i])})

	tag = args.tag or motif
	out = os.path.join(args.run, "implant_{}.tsv".format(tag))
	df = pandas.DataFrame(rows)
	df.to_csv(out, sep="\t", index=False)
	if raw:
		pandas.DataFrame(raw).to_csv(os.path.join(args.run,
			"implant_{}_raw.tsv".format(tag)), sep="\t", index=False)

	# The contrast, not the first row on its own, is the result.
	best = df.iloc[0]
	rest = df.iloc[1:]
	if len(rest):
		print("\n{} vs the controls: d_logcount {:+.4f} vs best control {:+.4f}"
			.format(best.protein, best.d_logcount, rest.d_logcount.max()))
		print("{:>26}: d_focus    {:+.5f} vs best control {:+.5f}"
			.format("", best.d_focus, rest.d_focus.max()))
	print("wrote", out)


if __name__ == "__main__":
	main()
