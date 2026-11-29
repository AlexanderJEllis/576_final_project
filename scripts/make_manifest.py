"""Join the ENCODE selection and UniProt table into the BindTrack manifest.

    python scripts/make_manifest.py metadata/encode_selection.tsv metadata/proteins.tsv \
        metadata/manifest.tsv [--root data/encode]

Paths in the manifest are relative to the project root. Fails if any expected
peaks or bigWig file is missing.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from encode_download import control_name  # noqa: E402


def main():
	p = argparse.ArgumentParser()
	p.add_argument("selection")
	p.add_argument("proteins")
	p.add_argument("out")
	p.add_argument("--root", default="data/encode")
	args = p.parse_args()

	prot = {r["tf"]: r["accession"] for r in
		csv.DictReader(open(args.proteins), delimiter="\t")}
	rows, missing = [], []
	for r in csv.DictReader(open(args.selection), delimiter="\t"):
		bw = os.path.join(args.root, "bigwig")
		ctl = control_name(r)
		row = {"name": r["name"], "tf": r["tf"], "protein": prot[r["tf"]],
			"family": r["family"], "split": r["split"],
			"peaks": os.path.join(args.root, "peaks", r["name"] + ".narrowPeak.gz"),
			"signal_plus": os.path.join(bw, r["name"] + ".+.bw"),
			"signal_minus": os.path.join(bw, r["name"] + ".-.bw"),
			"control_plus": os.path.join(bw, ctl + ".+.bw"),
			"control_minus": os.path.join(bw, ctl + ".-.bw")}
		missing += [v for k, v in row.items() if k in ("peaks", "signal_plus",
			"signal_minus", "control_plus", "control_minus") and not os.path.exists(v)]
		rows.append(row)
	if missing:
		sys.exit("missing files:\n  " + "\n  ".join(missing))
	with open(args.out, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
		w.writeheader()
		w.writerows(rows)
	print("wrote", len(rows), "rows to", args.out)


if __name__ == "__main__":
	main()
