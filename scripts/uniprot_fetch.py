"""Fetch the canonical reviewed (Swiss-Prot) human sequence for each TF in a selection TSV.

    python scripts/uniprot_fetch.py metadata/encode_selection.tsv metadata            # proteins.{fa,tsv}
    python scripts/uniprot_fetch.py metadata/encode_selection_v2.tsv metadata --tag v2  # proteins_v2.*

Each TF is resolved twice, by its Ensembl gene ID (from humantfs, the
`ensembl` column of the selection) and by its gene symbol, and the two must
agree on one reviewed human entry. If one route finds nothing, the other is
used and the `match` column says so. An entry is rejected (the script fails) if:
  - it is not reviewed Swiss-Prot, or the routes give different entries
  - it is a fragment
  - protein existence is weaker than "evidence at transcript level" (PE 1-2)
  - the sequence has characters outside the 20 standard amino acids, or is
    shorter than 50 residues

Writes <out>/proteins[_tag].fa (headers are UniProt accessions, canonical
isoform) and <out>/proteins[_tag].tsv.
"""

import argparse
import csv
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://rest.uniprot.org/uniprotkb/search"
FIELDS = "accession,id,gene_primary,gene_synonym,length,protein_existence,fragment,reviewed,sequence"
GOOD_EXISTENCE = ("Evidence at protein level", "Evidence at transcript level")
AA = set("ACDEFGHIKLMNPQRSTVWY")


def search(q):
	url = API + "?" + urllib.parse.urlencode({"query": q + " AND organism_id:9606 "
		"AND reviewed:true", "format": "tsv", "fields": FIELDS})
	time.sleep(0.5)  # stay well under UniProt's rate limit
	for i in range(8):
		try:
			with urllib.request.urlopen(url, timeout=60) as r:
				lines = r.read().decode().strip().split("\n")
			break
		except Exception as exc:
			if i == 7:
				raise
			print("retry", q, exc, file=sys.stderr)
			time.sleep(min(2 ** (i + 1), 120))
	return [dict(zip(lines[0].split("\t"), l.split("\t"))) for l in lines[1:]]


def resolve(tf, ensembl):
	by_gene = search("xref:ensembl-{}".format(ensembl)) if ensembl else []
	if len(by_gene) > 1:  # e.g. read-through loci: keep the entry named for this gene
		by_gene = [r for r in by_gene if r["Gene Names (primary)"] == tf]
	by_sym = [r for r in search("gene_exact:{}".format(tf))
		if r["Gene Names (primary)"] == tf]
	# Some loci encode extra reviewed products (CUX1 -> CASP, DDIT3 -> its
	# uORF peptide); the TF itself is the entry named <GENE>_HUMAN.
	for lst in (by_gene, by_sym):
		named = [r for r in lst if r["Entry Name"] == tf + "_HUMAN"]
		if len(lst) > 1 and len(named) == 1:
			lst[:] = named
	if len(by_gene) > 1 or len(by_sym) > 1:
		raise ValueError("{}: ambiguous ({} / {})".format(tf,
			[r["Entry"] for r in by_gene], [r["Entry"] for r in by_sym]))
	if by_gene and by_sym:
		if by_gene[0]["Entry"] != by_sym[0]["Entry"]:
			raise ValueError("{}: Ensembl {} -> {} but symbol -> {}".format(tf,
				ensembl, by_gene[0]["Entry"], by_sym[0]["Entry"]))
		return by_gene[0], "ensembl+symbol"
	if by_gene:
		return by_gene[0], "ensembl"
	if by_sym:
		return by_sym[0], "symbol"
	raise ValueError("{}: no reviewed human entry".format(tf))


def check(tf, r):
	seq = r["Sequence"]
	problems = []
	if r.get("Reviewed") != "reviewed":
		problems.append("not reviewed")
	if r.get("Fragment"):
		problems.append("fragment")
	if r["Protein existence"] not in GOOD_EXISTENCE:
		problems.append(r["Protein existence"])
	if set(seq) - AA:
		problems.append("non-standard residues {}".format(sorted(set(seq) - AA)))
	if len(seq) < 50:
		problems.append("length {}".format(len(seq)))
	if problems:
		raise ValueError("{} ({}): {}".format(tf, r["Entry"], "; ".join(problems)))


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("selection")
	p.add_argument("out")
	p.add_argument("--tag", default="")
	args = p.parse_args()
	os.makedirs(args.out, exist_ok=True)
	suffix = "_" + args.tag if args.tag else ""

	tfs = {}
	for r in csv.DictReader(open(args.selection), delimiter="\t"):
		tfs[r["tf"]] = r.get("ensembl", "")
	failures = []
	with open(os.path.join(args.out, "proteins{}.fa".format(suffix)), "w") as fa, \
		open(os.path.join(args.out, "proteins{}.tsv".format(suffix)), "w") as tsv:
		tsv.write("tf\taccession\tentry_name\tlength\tprotein_existence\tmatch\n")
		for tf in sorted(tfs):
			try:
				r, how = resolve(tf, tfs[tf])
				check(tf, r)
			except ValueError as exc:
				failures.append(str(exc))
				print("FAIL", exc, file=sys.stderr, flush=True)
				continue
			fa.write(">{} {}\n".format(r["Entry"], tf))
			seq = r["Sequence"]
			for i in range(0, len(seq), 60):
				fa.write(seq[i:i+60] + "\n")
			tsv.write("\t".join([tf, r["Entry"], r["Entry Name"], r["Length"],
				r["Protein existence"], how]) + "\n")
			print(tf, r["Entry"], r["Length"], how, flush=True)
	if failures:
		sys.exit("{} TFs failed:\n  {}".format(len(failures), "\n  ".join(failures)))


if __name__ == "__main__":
	main()
