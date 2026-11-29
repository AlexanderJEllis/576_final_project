"""Evaluate a trained run on the test chromosomes, per experiment.

    python -m bindtrack.evaluate --run runs/default [--protein-control shuffle]

Writes <run>/eval_<tag>.tsv with one row per experiment (train TFs and held-out
TFs, both on the test chromosomes) and prints a summary for each TF split.

--protein-control:
  none     use each example's own protein (default)
  shuffle  give each example a random protein from the bank. If the metrics do
           not drop, the model is not using the protein.
  fixed:K  give every example protein index K
"""

import argparse
import os

import numpy
import pandas
import torch

from . import engine
from .data import MultiTFDataset
from .train import load_run


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--run", required=True)
	p.add_argument("--which", default="best")
	p.add_argument("--chroms", nargs="*", default=None,
		help="default: data.test_chroms from the run config")
	p.add_argument("--protein-control", default="none")
	p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	p.add_argument("--batch-size", type=int, default=128)
	p.add_argument("--num-workers", type=int, default=4)
	args = p.parse_args()

	torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
	model, bank, cfg, meta = load_run(args.run, args.which, args.device)
	d = cfg["data"]
	chroms = args.chroms or d["test_chroms"]

	override = None
	n_prot = len(meta["proteins"])
	if args.protein_control == "shuffle":
		g = torch.Generator().manual_seed(0)
		override = lambda prot: torch.randint(n_prot, prot.shape, generator=g)
	elif args.protein_control.startswith("fixed:"):
		k = int(args.protein_control.split(":")[1])
		override = lambda prot: torch.full_like(prot, k)

	rows = []
	for split in ("train", "heldout"):
		try:
			ds = MultiTFDataset(d["prepared_dir"], d["genome_dir"], chroms,
				splits=(split,), jitter=False, reverse_complement=False)
		except ValueError:
			continue
		loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
			num_workers=args.num_workers)
		_, rec = engine.evaluate(model, bank, loader, args.device,
			cfg["train"]["dtype"], meta["count_loss_weight"], override)
		for e, name in enumerate(ds.experiments):
			info = ds.index["experiments"][name]
			s = engine.summarize(rec, rec["exp"] == e)
			rows.append({"experiment": name, "tf": info["tf"],
				"family": info["family"], "tf_split": split} | s)

	df = pandas.DataFrame(rows)
	tag = args.protein_control.replace(":", "")
	out = os.path.join(args.run, "eval_{}.tsv".format(tag))
	df.to_csv(out, sep="\t", index=False)
	cols = ["profile_pearson", "profile_jsd", "count_pearson", "count_spearman",
		"peak_auprc"]
	print(df.groupby("tf_split")[cols].median().to_string())
	print("wrote", out)


if __name__ == "__main__":
	main()
