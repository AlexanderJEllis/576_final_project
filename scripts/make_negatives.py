"""Shared GC-matched background regions for all experiments.

    python scripts/make_negatives.py metadata/manifest.tsv data/encode/reference/GRCh38_no_alt.fa \
        data/encode/gc_negatives.bed [--per-experiment 3000]

Samples up to --per-experiment peaks from every experiment and passes the union
to tangermeme's `extract_matching_loci`, the function behind `bpnet negatives`,
to get GC-matched genomic regions. Each experiment later drops the regions that
overlap its own TF's peaks (bindtrack.prepare).
"""

import argparse

import pandas
from tangermeme.match import extract_matching_loci

CHROMS = ["chr{}".format(i) for i in range(1, 23)] + ["chrX"]


def main():
	p = argparse.ArgumentParser()
	p.add_argument("manifest")
	p.add_argument("fasta")
	p.add_argument("out")
	p.add_argument("--per-experiment", type=int, default=3000)
	p.add_argument("--seed", type=int, default=0)
	args = p.parse_args()

	m = pandas.read_csv(args.manifest, sep="\t")
	peaks = []
	for i, f in enumerate(m["peaks"]):
		df = pandas.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2])
		df = df[df[0].isin(CHROMS)]
		peaks.append(df.sample(min(len(df), args.per_experiment),
			random_state=args.seed + i))
	peaks = pandas.concat(peaks, ignore_index=True)
	print("matching", len(peaks), "peaks", flush=True)

	neg = extract_matching_loci(loci=peaks, fasta=args.fasta, chroms=CHROMS,
		random_state=args.seed, verbose=True)
	neg.iloc[:, :3].to_csv(args.out, sep="\t", header=False, index=False)
	print("wrote", len(neg), "regions to", args.out)


if __name__ == "__main__":
	main()
