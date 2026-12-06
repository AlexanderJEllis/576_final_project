"""DBD-swap chimeras: does the model follow the DNA-binding domain?

    python scripts/make_chimeras.py --out metadata/chimeras [--pairs 30]

Picks training TFs (standard v2 split) from different DBD families whose
binding the per-TF bpnet-lite models predict well, pairs them, and writes for
each pair (A, B) two chimeric proteins:

  CHIM_<A>_<B>   A's sequence with A's DNA-binding region replaced by B's
  CHIM_<B>_<A>   the reverse

The DNA-binding region is the span from the first to the last annotated DBD
residue (metadata/protein_dbd.tsv). Outputs:

  pairs.tsv              one row per pair: experiments, TFs, accessions, families
  chimeras.fa            the chimeric sequences (embed with scripts/embed.sbatch)
  protein_dbd.tsv        metadata/protein_dbd.tsv plus the chimeras' DBD ranges
                         (B's ranges moved into the chimera), so runs with
                         protein_region: dbd crop chimeras the same way

scripts/swap_test.py then scores each trained model with A, B and both
chimeras on A's and B's test peaks.
"""

import argparse
import os

import numpy
import pandas


def read_fasta(path):
	seqs, name = {}, None
	for line in open(path):
		line = line.strip()
		if line.startswith(">"):
			name = line[1:].split()[0]
			seqs[name] = []
		elif line:
			seqs[name].append(line)
	return {k: "".join(v) for k, v in seqs.items()}


def ranges(s):
	return [tuple(map(int, r.split("-"))) for r in s.split(",")]


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--manifest", default="metadata/manifest_v2.tsv")
	p.add_argument("--fasta", default="metadata/proteins_v2.fa")
	p.add_argument("--dbd", default="metadata/protein_dbd.tsv")
	p.add_argument("--baseline", default="runs/k562_v2_bpnet/eval_none.tsv")
	p.add_argument("--out", default="metadata/chimeras")
	p.add_argument("--pairs", type=int, default=30)
	p.add_argument("--min-auprc", type=float, default=0.6)
	p.add_argument("--seed", type=int, default=0)
	args = p.parse_args()
	rng = numpy.random.default_rng(args.seed)

	m = pandas.read_csv(args.manifest, sep="\t")
	m = m[m.split == "train"]
	dbd = pandas.read_csv(args.dbd, sep="\t", keep_default_na=False)
	dbd = dbd[dbd.ranges != ""].set_index("accession")
	base = pandas.read_csv(args.baseline, sep="\t").set_index("experiment")
	seqs = read_fasta(args.fasta)

	m = m[m.protein.isin(dbd.index) & m.name.isin(base.index)].copy()
	m["auprc"] = base.loc[m.name, "peak_auprc"].values
	m["family1"] = m.family.map(lambda f: f.split(";")[0].strip())
	# DBD span no longer than half the protein, so the rest of the protein
	# (what a model could use to recognise the TF) is substantial.
	span = lambda a: (lambda r: r[-1][1] - r[0][0] + 1)(ranges(dbd.loc[a, "ranges"]))
	m["span_frac"] = [span(a) / len(seqs[a]) for a in m.protein]
	m = m[(m.auprc >= args.min_auprc) & (m.span_frac <= 0.5)]
	# The best two TFs of each family.
	pick = m.sort_values("auprc", ascending=False).groupby("family1").head(2)
	print("candidates:", len(pick), "from", pick.family1.nunique(), "families")

	cands = [(i, j) for i in range(len(pick)) for j in range(i + 1, len(pick))
		if pick.family1.iloc[i] != pick.family1.iloc[j]]
	order = rng.permutation(len(cands))
	used, pairs = {}, []
	for c in order:
		i, j = cands[c]
		a, b = pick.iloc[i], pick.iloc[j]
		if used.get(a["name"], 0) >= 3 or used.get(b["name"], 0) >= 3:
			continue
		used[a["name"]] = used.get(a["name"], 0) + 1
		used[b["name"]] = used.get(b["name"], 0) + 1
		pairs.append((a, b))
		if len(pairs) == args.pairs:
			break

	os.makedirs(args.out, exist_ok=True)
	rows, fa, extra = [], [], []
	for a, b in pairs:
		for x, y in ((a, b), (b, a)):
			rx, ry = ranges(dbd.loc[x.protein, "ranges"]), ranges(dbd.loc[y.protein, "ranges"])
			sx, sy = seqs[x.protein], seqs[y.protein]
			x0, x1 = rx[0][0], rx[-1][1]
			y0, y1 = ry[0][0], ry[-1][1]
			chim = sx[:x0 - 1] + sy[y0 - 1:y1] + sx[x1:]
			cid = "CHIM_{}_{}".format(x.tf, y.tf)
			shift = (x0 - 1) - (y0 - 1)
			new = ",".join("{}-{}".format(s + shift, e + shift) for s, e in ry)
			fa.append(">{} {} with the DNA-binding region of {}\n{}\n".format(
				cid, x.tf, y.tf, chim))
			extra.append({"accession": cid, "tf": cid, "length": len(chim),
				"ranges": new, "dbd_fraction": round(sum(e - s + 1 for s, e in ry)
				/ len(chim), 4)})
		rows.append({"exp_a": a["name"], "tf_a": a.tf, "protein_a": a.protein,
			"family_a": a.family1, "exp_b": b["name"], "tf_b": b.tf,
			"protein_b": b.protein, "family_b": b.family1,
			"chim_ab": "CHIM_{}_{}".format(a.tf, b.tf),
			"chim_ba": "CHIM_{}_{}".format(b.tf, a.tf)})
	pandas.DataFrame(rows).to_csv(os.path.join(args.out, "pairs.tsv"), sep="\t",
		index=False)
	with open(os.path.join(args.out, "chimeras.fa"), "w") as f:
		f.writelines(fa)
	full = pandas.read_csv(args.dbd, sep="\t", keep_default_na=False)
	pandas.concat([full, pandas.DataFrame(extra)]).to_csv(
		os.path.join(args.out, "protein_dbd.tsv"), sep="\t", index=False)
	print("wrote {} pairs, {} chimeras to {}".format(len(rows), len(fa), args.out))
	print(pandas.DataFrame(rows)[["tf_a", "family_a", "tf_b", "family_b"]]
		.to_string(index=False))


if __name__ == "__main__":
	main()
