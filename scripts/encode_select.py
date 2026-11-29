"""Select ENCODE K562 TF ChIP-seq experiments and resolve their files.

    python scripts/encode_select.py --out metadata/encode_selection.tsv          # v1
    python scripts/encode_select.py --mode all --keep metadata/encode_selection.tsv \
        --out metadata/encode_selection_v2.tsv                                    # v2

--mode plan (v1) keeps the hand-picked TFs in TF_PLAN. --mode all (v2) keeps
every TF that passes the quality filters below; see select_all().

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
import collections
import csv
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(__file__))
from encode_download import download  # noqa: E402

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


# --- v2: every TF that passes quality filters ------------------------------

# ENCODE audit WARNINGs that disqualify an experiment in --mode all, on top of
# any ERROR or NOT_COMPLIANT audit: borderline concordance means the replicates
# disagree. "low read depth" (< 20M usable fragments, the ENCODE4 standard) is
# allowed, because it removes most ENCODE2-era K562 data (GATA1, SPI1, REST,
# MYC, JUND, ...) whose peaks are reproducible; MIN_PEAKS still applies, and
# the `warnings` column records it so it can be filtered later.
EXCLUDE_WARNINGS = {"borderline replicate concordance"}
MIN_REPLICATES = 2
MIN_PEAKS = 2000
# New TFs from these DBD families are all held out (zero-shot families);
# the v1 RFX hold-out continues.
HELDOUT_FAMILIES = ("RFX", "Forkhead", "IRF")
HELDOUT_FRACTION = 0.2
MAIN = set(["chr{}".format(i) for i in range(1, 23)] + ["chrX"])


def count_peaks(path):
	with gzip.open(path, "rt") as f:
		return sum(1 for line in f if line.split("\t", 1)[0] in MAIN)


def new_split(tf, family):
	if any(f in family for f in HELDOUT_FAMILIES):
		return "heldout"
	h = int(hashlib.md5(tf.encode()).hexdigest(), 16) % 1000
	return "heldout" if h < HELDOUT_FRACTION * 1000 else "train"


def select_all(args, lambert):
	"""All K562 TF ChIP-seq experiments that pass these filters:

	  - released, GRCh38, no ERROR / NOT_COMPLIANT audits and none of
	    EXCLUDE_WARNINGS
	  - a single target gene that humantfs classifies as a TF (matched by
	    Entrez ID, falling back to the symbol)
	  - >= MIN_REPLICATES biological replicates with filtered BAMs, a control
	    with filtered BAMs, and >= MIN_PEAKS IDR thresholded peaks
	  - antibody against the endogenous protein, or a tagged construct
	    (eGFP/FLAG knock-in or transgene; the TF's own sequence is unchanged,
	    so the canonical UniProt sequence is used). The `construct` column
	    records which.

	One experiment per TF: the --keep (v1) experiment if it still passes,
	otherwise endogenous before tagged, then the most peaks. TFs in --keep keep
	their split; new TFs get new_split().
	"""
	keep = {r["tf"]: r for r in csv.DictReader(open(args.keep), delimiter="\t")} \
		if args.keep else {}
	by_entrez = {r["EntrezGene ID"]: r for r in lambert.values()}
	exps = search(type="Experiment", assay_title="TF ChIP-seq",
		**{"replicates.library.biosample.donor.organism.scientific_name": "Homo sapiens",
		"biosample_ontology.term_name": "K562"}, status="released",
		assembly="GRCh38", field=["accession", "target.genes.symbol",
		"target.genes.geneid", "audit",
		"replicates.library.biosample.genetic_modifications.@id",
		"possible_controls.accession", "date_released"])

	reasons = collections.Counter()
	cands = collections.defaultdict(list)
	for e in exps:
		a = e.get("audit", {})
		if a.get("ERROR") or a.get("NOT_COMPLIANT"):
			reasons["error/not compliant audit"] += 1
			continue
		bad = {w["category"] for w in a.get("WARNING", [])} & EXCLUDE_WARNINGS
		if bad:
			reasons["warning: " + ",".join(sorted(bad))] += 1
			continue
		genes = e.get("target", {}).get("genes", [])
		if len(genes) != 1:
			reasons["not a single gene"] += 1
			continue
		lam = by_entrez.get(str(genes[0].get("geneid"))) or \
			lambert.get(genes[0]["symbol"])
		if lam is None or lam["Is TF?"] != "Yes":
			reasons["not a TF (humantfs)"] += 1
			continue
		tagged = any("genetic_modifications" in r.get("library", {}).get(
			"biosample", {}) for r in e.get("replicates", []))
		e["_warnings"] = ",".join(sorted({w["category"] for w in
			a.get("WARNING", [])} & {"low read depth", "control low read depth"}))
		cands[lam["HGNC symbol"]].append((e, lam, "tagged" if tagged else
			"endogenous"))
	print("audit/target filters:", dict(reasons), file=sys.stderr)
	print(len(cands), "TFs with candidate experiments", file=sys.stderr, flush=True)

	peak_dir = os.path.join(args.root, "peaks")
	rows, dropped = [], collections.Counter()
	for tf in sorted(cands):
		opts = sorted(cands[tf], key=lambda x: (x[0]["accession"] !=
			keep.get(tf, {}).get("name"), x[2] != "endogenous"))
		best = None
		for e, lam, construct in opts:
			files = files_of(e["accession"])
			peaks, bams = pick_peaks(files), pick_bams(files)
			if peaks is None or len(bams) < MIN_REPLICATES:
				dropped["peaks/replicates missing"] += 1
				continue
			ctls = [c["accession"] for c in e.get("possible_controls", [])]
			ctl_bams = []
			for c in ctls:
				ctl_bams += pick_bams(files_of(c))
			if not ctl_bams:
				dropped["no control BAMs"] += 1
				continue
			path = download(peaks["accession"], os.path.join(peak_dir,
				e["accession"] + ".narrowPeak.gz"))
			n = count_peaks(path)
			if n < MIN_PEAKS:
				dropped["< {} peaks".format(MIN_PEAKS)] += 1
				continue
			fam = keep[tf]["family"] if tf in keep else lam["DBD"]
			row = {"name": e["accession"], "tf": tf, "family": fam,
				"split": keep[tf]["split"] if tf in keep else new_split(tf, fam),
				"dbd": lam["DBD"], "ensembl": lam["Ensembl ID"],
				"construct": construct, "n_peaks": n, "warnings": e["_warnings"],
				"controls": ",".join(ctls),
				"peaks": peaks["accession"],
				"bams": ",".join(f["accession"] for f in bams),
				"control_bams": ",".join(f["accession"] for f in ctl_bams),
				"bam_gb": round(sum(f["file_size"] for f in bams) / 1e9, 2),
				"control_bam_gb": round(sum(f["file_size"] for f in ctl_bams) / 1e9, 2)}
			# endogenous before tagged, full depth before low depth, then most peaks
			rank = lambda r: (r["construct"], r["warnings"] != "", -r["n_peaks"])
			if best is None or rank(row) < rank(best):
				best = row
			if e["accession"] == keep.get(tf, {}).get("name"):
				break  # the v1 experiment still passes: keep it
		if best is None:
			print("no passing experiment for", tf, file=sys.stderr)
			continue
		rows.append(best)
		print(tf, best["name"], best["construct"], best["n_peaks"], best["split"],
			flush=True)
	print("dropped experiments:", dict(dropped), file=sys.stderr)
	lost = sorted(set(keep) - {r["tf"] for r in rows})
	if lost:
		print("v1 TFs that no longer pass:", lost, file=sys.stderr)
	return sorted(rows, key=lambda r: (r["family"], r["tf"]))


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--out", required=True)
	p.add_argument("--mode", choices=["plan", "all"], default="plan")
	p.add_argument("--keep", help="--mode all: earlier selection whose TFs keep "
		"their experiment (if it still passes) and split")
	p.add_argument("--root", default="data/encode", help="peaks are saved here")
	p.add_argument("--humantfs", default="data/encode/humantfs_v1.01.csv",
		help="humantfs.ccbr.utoronto.ca/download/v_1.01/DatabaseExtract_v_1.01.csv")
	args = p.parse_args()

	if args.mode == "all":
		lambert = {r["HGNC symbol"]: r for r in csv.DictReader(open(args.humantfs))}
		rows = select_all(args, lambert)
		with open(args.out, "w", newline="") as f:
			w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
			w.writeheader()
			w.writerows(rows)
		print("wrote", len(rows), "experiments to", args.out)
		return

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
