"""Shared GC-matched background regions for all experiments.

    python scripts/make_negatives.py metadata/manifest.tsv data/encode/reference/GRCh38_no_alt.fa \
        data/encode/gc_negatives.bed [--per-experiment 3000]
    python scripts/make_negatives.py ... --stride 528 --genome-dir data/genome_grch38

Samples up to --per-experiment peaks from every experiment and finds GC-matched
genomic regions for the union. Each experiment later drops the regions that
overlap its own TF's peaks (bindtrack.prepare).

Default: tangermeme's `extract_matching_loci`, the function behind `bpnet
negatives` (used for v1 and v2). It tiles the genome into non-overlapping
in_window windows, which leaves too few high-GC candidates when many peaks are
matched at once: for v2 (223,000 peaks) every GC bin above 0.54 ran out and
was filled from lower bins (KS 0.097).

--stride S: candidate windows start every S bp instead, and chosen windows
may overlap by up to half a window, which about doubles the high-GC supply
(S = 529 for in_window 2114). GC is computed the same way (G+C over the
in_window centred on the summit; windows with >= 10% N skipped), in the same
0.02 bins, and a bin that runs short borrows from the nearest bins as
tangermeme does. Candidates overlapping a sampled peak are excluded. A bin can
still come up short, which is why v2b also matches fewer peaks (600 per
experiment); each experiment only uses 20,000 of the shared regions anyway.
"""

import argparse
import os
import sys

import numpy
import pandas

CHROMS = ["chr{}".format(i) for i in range(1, 23)] + ["chrX"]


def sample_peaks(manifest, per_experiment, seed):
	m = pandas.read_csv(manifest, sep="\t")
	peaks = []
	for i, f in enumerate(m["peaks"]):
		df = pandas.read_csv(f, sep="\t", header=None)
		df = df[df[0].isin(CHROMS)]
		peaks.append(df.sample(min(len(df), per_experiment), random_state=seed + i))
	return pandas.concat(peaks, ignore_index=True)


def strided_matching(peaks, genome_dir, in_window, stride, max_n_perc, bin_width,
	seed):
	sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
	from bindtrack.genome import Genome
	g = Genome(genome_dir)
	rng = numpy.random.default_rng(seed)
	half = in_window // 2
	n_bins = int(round(1 / bin_width)) + 1

	# window centre: the narrowPeak summit, as in training (data.summits)
	mid = (peaks[1] + peaks[2]) // 2
	if peaks.shape[1] > 9:
		mid = (peaks[1] + peaks[9]).where(peaks[9] >= 0, mid)
	pk = pandas.DataFrame({"chrom": peaks[0].astype(str), "c": mid.astype(int)})

	peak_gc, cands = [], []
	for chrom in CHROMS:
		codes = numpy.asarray(g._get(chrom))
		gc = numpy.concatenate([[0], numpy.cumsum((codes == 1) | (codes == 2),
			dtype=numpy.int64)])
		nn = numpy.concatenate([[0], numpy.cumsum(codes == 4, dtype=numpy.int64)])
		L = len(codes)
		c = pk.c[pk.chrom == chrom].to_numpy()
		s = numpy.clip(c - half, 0, L - in_window)
		ok = (nn[s + in_window] - nn[s]) / in_window < max_n_perc
		peak_gc.append((gc[s + in_window] - gc[s])[ok] / in_window)

		starts = numpy.arange(0, L - in_window, stride)
		frac_n = (nn[starts + in_window] - nn[starts]) / in_window
		frac_gc = (gc[starts + in_window] - gc[starts]) / in_window
		keep = frac_n < max_n_perc
		# drop windows overlapping any sampled peak window
		if len(c):
			cs = numpy.sort(c)
			j = numpy.searchsorted(cs, starts - half)
			hit = (j < len(cs)) & (cs[numpy.minimum(j, len(cs) - 1)] < starts + in_window + half)
			keep &= ~hit
		cands.append(pandas.DataFrame({"chrom": chrom, "start": starts[keep],
			"gc": frac_gc[keep]}))
		print(chrom, "candidates", int(keep.sum()), flush=True)

	peak_gc = numpy.concatenate(peak_gc)
	cands = pandas.concat(cands, ignore_index=True)
	to_bin = lambda x: ((x + bin_width / 2) // bin_width).astype(int)
	need = numpy.bincount(to_bin(peak_gc), minlength=n_bins)
	cands["bin"] = to_bin(cands.gc.to_numpy())
	cands = cands.sample(frac=1, random_state=seed).reset_index(drop=True)
	pools = {b: df for b, df in cands.groupby("bin")}
	have = numpy.array([len(pools.get(b, ())) for b in range(n_bins)])

	# Take from the same bin first, then from the nearest bins (tangermeme's rule).
	take = numpy.minimum(have, need)
	left, short = have - take, need - take
	for i in range(n_bins - 1, -1, -1):
		for off in range(1, n_bins):
			for j in (i + off, i - off):
				if short[i] and 0 <= j < n_bins:
					k = min(left[j], short[i])
					left[j] -= k
					short[i] -= k
					take[j] += k

	# Windows may overlap by at most half a window (also across bins).
	radius = -(-(in_window // 2) // stride) - 1
	used = {}
	chosen = []
	for b in range(n_bins):
		if take[b] == 0:
			continue
		picked = []
		for row in pools[b].itertuples(index=False):
			occ = used.setdefault(row.chrom, set())
			i = row.start // stride
			if any(i + d in occ for d in range(-radius, radius + 1)):
				continue
			occ.add(i)
			picked.append(row)
			if len(picked) == take[b]:
				break
		chosen.append(pandas.DataFrame(picked))
	chosen = pandas.concat(chosen, ignore_index=True)

	print("GC bin\tcandidates\tpeaks\tchosen")
	got = numpy.bincount(chosen.bin, minlength=n_bins)
	for b in range(n_bins):
		if have[b] or need[b]:
			print("{:.2f}\t{}\t{}\t{}".format(b * bin_width, have[b], need[b], got[b]))
	from scipy.stats import ks_2samp
	print("KS (GC values, peaks vs chosen): {:.4f}".format(
		ks_2samp(peak_gc, chosen.gc).statistic))
	print("KS (binned, tangermeme's statistic): {:.4f}".format(
		numpy.abs(numpy.cumsum(need) / need.sum() - numpy.cumsum(got) / got.sum()).max()))
	chosen["end"] = chosen.start + in_window
	return chosen.sort_values(["chrom", "start"])[["chrom", "start", "end"]]


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("manifest")
	p.add_argument("fasta")
	p.add_argument("out")
	p.add_argument("--per-experiment", type=int, default=3000)
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--stride", type=int, default=None,
		help="strided candidate windows (see above); default: tangermeme tiling")
	p.add_argument("--genome-dir", default="data/genome_grch38")
	p.add_argument("--in-window", type=int, default=2114)
	args = p.parse_args()

	peaks = sample_peaks(args.manifest, args.per_experiment, args.seed)
	print("matching", len(peaks), "peaks", flush=True)

	if args.stride:
		neg = strided_matching(peaks, args.genome_dir, args.in_window, args.stride,
			0.1, 0.02, args.seed)
	else:
		from tangermeme.match import extract_matching_loci
		neg = extract_matching_loci(loci=peaks.iloc[:, :3], fasta=args.fasta,
			chroms=CHROMS, random_state=args.seed, verbose=True)
	neg.iloc[:, :3].to_csv(args.out, sep="\t", header=False, index=False)
	print("wrote", len(neg), "regions to", args.out)


if __name__ == "__main__":
	main()
