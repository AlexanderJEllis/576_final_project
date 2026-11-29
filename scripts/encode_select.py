"""Select ENCODE K562 TF ChIP-seq experiments and resolve their files.

    python scripts/encode_select.py --out metadata/encode_selection.tsv

Which experiments are eligible:
  - Homo sapiens, K562, GRCh38, released TF ChIP-seq
  - no ERROR or NOT_COMPLIANT audits
  - antibody against the endogenous protein (experiments on tagged constructs
    are skipped, because their protein sequence differs)
  - a single target gene, which Lambert et al. 2018 (humantfs) classifies as a TF

Only TFs listed in TF_PLAN below are kept, one experiment per TF (the most
recently released). For each experiment this resolves:
  - the default IDR thresholded peaks (bed narrowPeak, preferred_default)
  - the filtered GRCh38 BAMs of every biological replicate
  - the filtered GRCh38 BAMs of its control experiment

Output: one row per experiment, with file accessions, download URLs, sizes,
the DBD family and the train/heldout split.
"""

import argparse
import csv
import json
import sys
import time
import urllib.request

ENCODE = "https://www.encodeproject.org"

# family -> TFs. A trailing "*" marks a held-out TF; the whole RFX family is held out.
TF_PLAN = {
	"bZIP": "ATF1 ATF2 ATF3 ATF7* CREB1 CREM JUN JUND JUNB* MAFF* MAFK NFE2 BACH1 CEBPB",
	"bHLH": "MAX MYC MNT MXI1* USF2 ARNT BHLHE40* TAL1 SREBF1",
	"Ets": "ELF1 ELF4* ELK1 ETV6 SPI1",
	"C2H2 ZF": "CTCF EGR1 SP1 KLF16* MAZ REST ZBTB33 ZNF384",
	"Nuclear receptor": "NR2F1 NR2F2 NR2F6* NR2C1 ESRRA THRA",
	"GATA": "GATA1 GATA2*",
	"HMG/Sox": "TCF7 TCF7L2 LEF1*",
	"RFX": "RFX1* RFX5*",
}


def get(path, retries=5):
	url = path if path.startswith("http") else ENCODE + path
	for i in range(retries):
		try:
			req = urllib.request.Request(url, headers={"Accept": "application/json"})
			with urllib.request.urlopen(req, timeout=120) as r:
				return json.load(r)
		except Exception as exc:  # network hiccups: back off and retry
			if i == retries - 1:
				raise
			print("retry", url, exc, file=sys.stderr)
			time.sleep(2 ** i)


def search(**params):
	q = "&".join("{}={}".format(k, v.replace(" ", "+")) for k, vs in params.items()
		for v in (vs if isinstance(vs, list) else [vs]))
	return get("/search/?{}&limit=all&format=json".format(q))["@graph"]


def files_of(accession):
	return search(type="File", dataset="/experiments/{}/".format(accession),
		status="released", assembly="GRCh38",
		field=["accession", "output_type", "file_format", "file_type", "file_size",
			"biological_replicates", "preferred_default", "date_created",
			"href", "md5sum"])


def pick_bams(files):
	"""Newest filtered BAM per biological replicate."""
	best = {}
	for f in files:
		if f.get("output_type") != "alignments" or f.get("file_format") != "bam":
			continue
		reps = tuple(f.get("biological_replicates", []))
		if len(reps) != 1:
			continue
		if reps not in best or f["date_created"] > best[reps]["date_created"]:
			best[reps] = f
	return [best[k] for k in sorted(best)]


def pick_peaks(files):
	cands = [f for f in files if f.get("file_type") == "bed narrowPeak" and
		f.get("output_type") in ("conservative IDR thresholded peaks",
		"IDR thresholded peaks")]
	pref = [f for f in cands if f.get("preferred_default")]
	cands = sorted(pref or cands, key=lambda f: f["date_created"], reverse=True)
	return cands[0] if cands else None


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--out", required=True)
	p.add_argument("--humantfs", default="data/encode/humantfs_v1.01.csv",
		help="humantfs.ccbr.utoronto.ca/download/v_1.01/DatabaseExtract_v_1.01.csv")
	args = p.parse_args()

	plan = {}
	for fam, tfs in TF_PLAN.items():
		for tf in tfs.split():
			held = tf.endswith("*")
			plan[tf.rstrip("*")] = (fam, "heldout" if held else "train")

	lambert = {r["HGNC symbol"]: r for r in csv.DictReader(open(args.humantfs))}
	exps = search(type="Experiment", assay_title="TF ChIP-seq",
		**{"replicates.library.biosample.donor.organism.scientific_name": "Homo sapiens",
		"biosample_ontology.term_name": "K562"}, status="released",
		assembly="GRCh38", field=["accession", "target.genes.symbol", "audit",
		"replicates.library.biosample.genetic_modifications.@id",
		"possible_controls.accession", "date_released"])

	chosen = {}
	for e in exps:
		a = e.get("audit", {})
		if a.get("ERROR") or a.get("NOT_COMPLIANT"):
			continue
		if any("genetic_modifications" in r.get("library", {}).get("biosample", {})
			for r in e.get("replicates", [])):
			continue
		genes = [g["symbol"] for g in e.get("target", {}).get("genes", [])]
		if len(genes) != 1 or genes[0] not in plan:
			continue
		if lambert.get(genes[0], {}).get("Is TF?") != "Yes":
			continue
		if genes[0] not in chosen or e["date_released"] > chosen[genes[0]]["date_released"]:
			chosen[genes[0]] = e

	missing = sorted(set(plan) - set(chosen))
	if missing:
		print("no eligible experiment for:", missing, file=sys.stderr)

	rows = []
	for tf in sorted(chosen, key=lambda t: (plan[t][0], t)):
		e = chosen[tf]
		files = files_of(e["accession"])
		peaks, bams = pick_peaks(files), pick_bams(files)
		ctls = [c["accession"] for c in e.get("possible_controls", [])]
		ctl_bams = []
		for c in ctls:
			ctl_bams += pick_bams(files_of(c))
		if peaks is None or not bams or not ctl_bams:
			print("skip", tf, e["accession"], "peaks" if peaks is None else "",
				"bams" if not bams else "", "controls" if not ctl_bams else "",
				file=sys.stderr)
			continue
		rows.append({
			"name": e["accession"], "tf": tf, "family": plan[tf][0],
			"split": plan[tf][1], "dbd": lambert[tf]["DBD"],
			"ensembl": lambert[tf]["Ensembl ID"], "controls": ",".join(ctls),
			"peaks": peaks["accession"],
			"bams": ",".join(f["accession"] for f in bams),
			"control_bams": ",".join(f["accession"] for f in ctl_bams),
			"bam_gb": round(sum(f["file_size"] for f in bams) / 1e9, 2),
			"control_bam_gb": round(sum(f["file_size"] for f in ctl_bams) / 1e9, 2),
		})
		print(tf, e["accession"], rows[-1]["bam_gb"], "GB", flush=True)

	with open(args.out, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
		w.writeheader()
		w.writerows(rows)
	print("wrote", len(rows), "experiments to", args.out)


if __name__ == "__main__":
	main()
