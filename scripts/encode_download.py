"""Download ENCODE files for the selection and build stranded 5'-end count bigWigs.

    python scripts/encode_download.py metadata/encode_selection.tsv --list   # show tasks
    python scripts/encode_download.py metadata/encode_selection.tsv --task reference
    python scripts/encode_download.py metadata/encode_selection.tsv --task 7

Tasks (an array job runs them as indices 0..N-1; see scripts/encode_download.sbatch):
  reference    GRCh38 no-alt analysis set FASTA (NCBI) with .fai and
               chrom sizes, plus the ENCODE blacklist (ENCFF356LFX)
  <index>      one experiment (IDR peaks + replicate BAMs) or one unique control
               set (control BAMs). The BAMs are md5-checked, merged into
               <bigwig>/<name>.+.bw / .-.bw with bpnet-lite's bam2bw, then
               deleted, so at most one task's BAMs (<15 GB) are on disk at once.

Layout under --root (default data/encode):
  reference/   GRCh38_no_alt.fa(.fai), GRCh38_no_alt.chrom.sizes, blacklist.bed.gz
  peaks/       <experiment>.narrowPeak.gz
  bigwig/      <experiment>.{+,-}.bw and ctl_<controls>.{+,-}.bw
  tmp/         BAMs in flight
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

ENCODE = "https://www.encodeproject.org"
# The GRCh38 no-alt analysis set that ENCODE aligns to, from NCBI (ENCODE's
# portal only offers it inside a BWA index tarball).
FASTA_URL = ("https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/"
	"GCA_000001405.15_GRCh38/seqs_for_alignment_pipelines.ucsc_ids/"
	"GCA_000001405.15_GRCh38_no_alt_analysis_set.fna.gz")
FASTA_MD5 = "a08035b6a6e31780e96a34008ff21bd6"
BLACKLIST = "ENCFF356LFX"
MAIN_CHROMS = ["chr{}".format(i) for i in range(1, 23)] + ["chrX", "chrY"]


def control_name(row):
	return "ctl_" + "_".join(sorted(row["controls"].split(",")))


def tasks(rows):
	out, seen = [], set()
	for r in rows:
		out.append(("experiment", r))
	for r in rows:
		n = control_name(r)
		if n not in seen:
			seen.add(n)
			out.append(("control", r))
	return out


def meta(acc):
	req = urllib.request.Request("{}/files/{}/?format=json".format(ENCODE, acc),
		headers={"Accept": "application/json"})
	with urllib.request.urlopen(req, timeout=120) as r:
		return json.load(r)


def md5(path):
	h = hashlib.md5()
	with open(path, "rb") as f:
		for block in iter(lambda: f.read(1 << 24), b""):
			h.update(block)
	return h.hexdigest()


def curl(url, dest, check=True, attempts=10):
	"""curl with resume: connection resets mid-transfer (common on large files)
	continue from where they stopped instead of failing the task."""
	for i in range(attempts):
		r = subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-all-errors",
			"--retry-delay", "10", "-C", "-", "-o", dest, url])
		if r.returncode == 0:
			return True
		print("curl exit", r.returncode, "for", url, "- resuming", file=sys.stderr,
			flush=True)
		time.sleep(20)
	if check:
		raise RuntimeError("curl failed for " + url)
	return False


def fetch_url(url, dest, expected_md5):
	if os.path.exists(dest) and md5(dest) == expected_md5:
		return dest
	os.makedirs(os.path.dirname(dest), exist_ok=True)
	curl(url, dest + ".part")
	if md5(dest + ".part") != expected_md5:
		raise RuntimeError("md5 mismatch for " + url)
	os.replace(dest + ".part", dest)
	return dest


def download(acc, dest):
	"""Download an ENCODE file to dest, verifying its md5; skip if already valid."""
	m = meta(acc)
	if os.path.exists(dest) and md5(dest) == m["md5sum"]:
		return dest
	os.makedirs(os.path.dirname(dest), exist_ok=True)
	url = ENCODE + m["href"]
	for i in range(5):
		if os.path.exists(dest + ".part"):
			os.remove(dest + ".part")
		curl(url, dest + ".part", check=False)
		if os.path.exists(dest + ".part") and md5(dest + ".part") == m["md5sum"]:
			os.replace(dest + ".part", dest)
			print("downloaded", acc, round(os.path.getsize(dest) / 1e9, 2), "GB",
				flush=True)
			return dest
		print("md5 mismatch or failed download for", acc, "attempt", i,
			file=sys.stderr, flush=True)
		time.sleep(30)
	raise RuntimeError("could not download {}".format(acc))


def reference(root):
	ref = os.path.join(root, "reference")
	fa = os.path.join(ref, "GRCh38_no_alt.fa")
	if not os.path.exists(fa + ".fai"):
		gz = fetch_url(FASTA_URL, os.path.join(ref, "GRCh38_no_alt.fna.gz"),
			FASTA_MD5)
		with gzip.open(gz, "rb") as fin, open(fa + ".part", "wb") as fout:
			shutil.copyfileobj(fin, fout, 1 << 24)
		os.replace(fa + ".part", fa)
		os.remove(gz)
		import pyfaidx
		pyfaidx.Faidx(fa)
	sizes = os.path.join(ref, "GRCh38_no_alt.chrom.sizes")
	with open(fa + ".fai") as f, open(sizes, "w") as out:
		for line in f:
			name, length = line.split("\t")[:2]
			if name in MAIN_CHROMS:
				out.write("{}\t{}\n".format(name, length))
	download(BLACKLIST, os.path.join(ref, "blacklist.bed.gz"))


def bams_to_bigwig(accs, name, root, threads):
	sizes = os.path.join(root, "reference", "GRCh38_no_alt.chrom.sizes")
	if not os.path.exists(sizes):
		raise RuntimeError("run --task reference first")
	out = os.path.join(root, "bigwig", name)
	if os.path.exists(out + ".+.bw") and os.path.exists(out + ".-.bw"):
		print("exists", out, flush=True)
		return
	os.makedirs(os.path.dirname(out), exist_ok=True)
	tmp = os.path.join(root, "tmp", name)
	bams = [download(a, os.path.join(tmp, a + ".bam")) for a in accs]
	# bam2bw discards (and reports) reads on contigs missing from the sizes
	# file, so only the main chromosomes are kept.
	subprocess.run([os.path.join(os.path.dirname(sys.executable), "bam2bw"),
		*bams, "-s", sizes, "-n", out + ".tmp", "-p", str(min(threads, len(bams)))],
		check=True)
	for strand in "+-":
		os.replace("{}.tmp.{}.bw".format(out, strand), "{}.{}.bw".format(out, strand))
	shutil.rmtree(tmp)
	print("wrote", out, flush=True)


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("selection")
	p.add_argument("--root", default="data/encode")
	p.add_argument("--task", help="'reference' or a task index")
	p.add_argument("--list", action="store_true")
	args = p.parse_args()

	rows = list(csv.DictReader(open(args.selection), delimiter="\t"))
	ts = tasks(rows)
	if args.list or args.task is None:
		for i, (kind, r) in enumerate(ts):
			print(i, kind, r["name"] if kind == "experiment" else control_name(r))
		print("n_tasks", len(ts))
		return

	threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 2))
	if args.task == "reference":
		reference(args.root)
		return

	kind, r = ts[int(args.task)]
	if kind == "experiment":
		download(r["peaks"], os.path.join(args.root, "peaks",
			r["name"] + ".narrowPeak.gz"))
		bams_to_bigwig(r["bams"].split(","), r["name"], args.root, threads)
	else:
		bams_to_bigwig(r["control_bams"].split(","), control_name(r), args.root,
			threads)


if __name__ == "__main__":
	main()
