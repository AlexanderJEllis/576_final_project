"""DNA-binding residue ranges from UniProt, for the attention analysis.

    python scripts/uniprot_dbd.py metadata/proteins.tsv metadata/proteins_v2.tsv \
        --out metadata/protein_dbd.tsv

A residue counts as DNA-binding domain (DBD) if UniProt annotates it as
  - a "DNA-binding region" (DNA_BIND: homeobox, forkhead, nuclear receptor,
    RFX winged helix, IRF, ...), or
  - a zinc finger (ZN_FING: C2H2, GATA, ...), or
  - a Domain whose name is a known DBD (bHLH, bZIP, ETS, HMG box, ...; see
    DBD_DOMAINS), since UniProt files those as domains, not DNA_BIND.
Writes accession, tf, length, ranges (1-based, inclusive), dbd_fraction.
"""

import argparse
import csv
import re
import sys
import time
import urllib.parse
import urllib.request

API = "https://rest.uniprot.org/uniprotkb/search"
DBD_DOMAINS = ("bHLH", "bZIP", "ETS", "HMG box", "T-box", "TEA", "SAND", "RHD",
	"CXXC", "MBD", "Homeobox", "Paired", "POU", "CUT", "AT hook", "ARID", "Runt",
	"BED-type", "THAP", "Myb", "SANT", "HTH", "CP2", "Grh/CP2", "CSL", "NF-Y",
	"SMAD", "MH1", "Copine", "GT1", "E2F", "Tryptophan pentad", "IRF",
	"RFX", "Forkhead", "Nuclear receptor", "CG-1", "GTF2I", "Pipsqueak",
	"TBP", "Cold-shock", "CENP-B", "Brinker", "PAX")
FEATURE = re.compile(r'(DNA_BIND|ZN_FING|DOMAIN) (\d+)\.\.(\d+); /note="([^"]*)"')


def fetch(accs):
	q = " OR ".join("accession:" + a for a in accs)
	url = API + "?" + urllib.parse.urlencode({"query": q, "format": "tsv",
		"fields": "accession,length,ft_dna_bind,ft_zn_fing,ft_domain",
		"size": 500})
	for i in range(6):
		try:
			with urllib.request.urlopen(url, timeout=120) as r:
				lines = r.read().decode().strip().split("\n")
			return [dict(zip(lines[0].split("\t"), l.split("\t"))) for l in lines[1:]]
		except Exception as exc:
			print("retry", exc, file=sys.stderr)
			time.sleep(2 ** (i + 1))
	raise RuntimeError("UniProt query failed")


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("proteins", nargs="+")
	p.add_argument("--out", required=True)
	args = p.parse_args()

	tf = {}
	for f in args.proteins:
		for r in csv.DictReader(open(f), delimiter="\t"):
			tf[r["accession"]] = r["tf"]
	accs = sorted(tf)
	rows = []
	for i in range(0, len(accs), 50):
		for r in fetch(accs[i:i+50]):
			feats = " ".join(r.get(k, "") for k in ("DNA binding", "Zinc finger",
				"Domain [FT]"))
			ranges = []
			for kind, a, b, note in FEATURE.findall(feats):
				if kind == "DOMAIN" and not any(d.lower() in note.lower()
					for d in DBD_DOMAINS):
					continue
				ranges.append((int(a), int(b)))
			length = int(r["Length"])
			covered = set()
			for a, b in ranges:
				covered.update(range(a, b + 1))
			rows.append({"accession": r["Entry"], "tf": tf[r["Entry"]],
				"length": length,
				"ranges": ",".join("{}-{}".format(a, b) for a, b in sorted(ranges)),
				"dbd_fraction": round(len(covered) / length, 4)})
		time.sleep(1)
	missing = set(accs) - {r["accession"] for r in rows}
	if missing:
		sys.exit("not returned by UniProt: {}".format(sorted(missing)))
	rows.sort(key=lambda r: r["tf"])
	with open(args.out, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
		w.writeheader()
		w.writerows(rows)
	none = [r["tf"] for r in rows if not r["ranges"]]
	print("wrote", len(rows), "proteins;", len(none), "without an annotated DBD:",
		none)


if __name__ == "__main__":
	main()
