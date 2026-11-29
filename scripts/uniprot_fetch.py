"""Fetch the canonical reviewed (Swiss-Prot) human sequence for each TF in a selection TSV.

    python scripts/uniprot_fetch.py metadata/encode_selection.tsv metadata

Writes <out>/proteins.fa (headers are UniProt accessions) and <out>/proteins.tsv
(tf, accession, entry name, length). Fails if a gene symbol does not resolve to
exactly one reviewed entry whose primary gene name matches.
"""

import csv
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://rest.uniprot.org/uniprotkb/search"


def query(gene):
	q = "gene_exact:{} AND organism_id:9606 AND reviewed:true".format(gene)
	url = API + "?" + urllib.parse.urlencode({"query": q, "format": "tsv",
		"fields": "accession,id,gene_primary,length,sequence"})
	for i in range(5):
		try:
			with urllib.request.urlopen(url, timeout=60) as r:
				lines = r.read().decode().strip().split("\n")
			break
		except Exception as exc:
			if i == 4:
				raise
			print("retry", gene, exc, file=sys.stderr)
			time.sleep(2 ** i)
	rows = [dict(zip(lines[0].split("\t"), l.split("\t"))) for l in lines[1:]]
	rows = [r for r in rows if r["Gene Names (primary)"] == gene]
	if len(rows) != 1:
		raise ValueError("{}: expected 1 reviewed entry, got {}".format(gene,
			[r["Entry"] for r in rows]))
	return rows[0]


def main():
	sel, out = sys.argv[1], sys.argv[2]
	os.makedirs(out, exist_ok=True)
	tfs = sorted({r["tf"] for r in csv.DictReader(open(sel), delimiter="\t")})
	with open(os.path.join(out, "proteins.fa"), "w") as fa, \
		open(os.path.join(out, "proteins.tsv"), "w") as tsv:
		tsv.write("tf\taccession\tentry_name\tlength\n")
		for tf in tfs:
			r = query(tf)
			fa.write(">{} {}\n".format(r["Entry"], tf))
			seq = r["Sequence"]
			for i in range(0, len(seq), 60):
				fa.write(seq[i:i+60] + "\n")
			tsv.write("\t".join([tf, r["Entry"], r["Entry Name"], r["Length"]]) + "\n")
			print(tf, r["Entry"], r["Length"], flush=True)


if __name__ == "__main__":
	main()
