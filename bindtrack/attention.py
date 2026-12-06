"""How spread out is the cross-attention over protein residues?

    python -m bindtrack.attention --run runs/k562_v1_crossattn [--dbd metadata/protein_dbd.tsv]

For test-chromosome peaks (up to --per-experiment per experiment, train and
held-out TFs), every cross-attention / crossfilm block's weights are recorded
for the DNA positions in the output window. Per (experiment, block, head):

  norm_entropy     H / log(T): 1 = uniform over the T residues, 0 = one residue
  eff_residues     exp(H) / T: the fraction of residues effectively attended
  max_weight       mean over positions of the largest single weight (1/T if uniform)
  position_tv      mean total-variation distance between each DNA position's
                   attention and the window-average attention. 0 means every
                   position reads the same mixture, i.e. the block acts like a
                   pooled (FiLM-style) protein summary.
  dbd_mass         attention mass on annotated DNA-binding-domain residues
  dbd_enrichment   dbd_mass / DBD fraction of the sequence (1 = no preference)
  argmax_rel_pos   mean position of each DNA position's most-attended residue,
                   as a fraction of the protein length (0 = N-terminus)
  argmax_terminal  fraction of DNA positions whose most-attended residue is the
                   first or last residue

Writes <run>/attention_spread.tsv and prints medians per block.
"""

import argparse
import os

import numpy
import pandas
import torch

from .data import MultiTFDataset
from .train import load_run


def dbd_masks(path, proteins, bank):
	"""(n_proteins, bank width) bool, True on annotated DBD residues, in the
	bank's coordinates (which are cropped if the run used protein_region: dbd)."""
	max_len = bank.emb.shape[1]
	regions = getattr(bank, "regions", None) or [None] * len(proteins)
	masks = torch.zeros(len(proteins), max_len, dtype=torch.bool)
	has = torch.zeros(len(proteins), dtype=torch.bool)
	if path is None or not os.path.exists(path):
		return masks, has
	d = pandas.read_csv(path, sep="\t", keep_default_na=False).set_index("accession")
	for i, p in enumerate(proteins):
		if p not in d.index or not d.loc[p, "ranges"]:
			continue
		full = torch.zeros(int(d.loc[p, "length"]) + 1, dtype=torch.bool)
		for r in d.loc[p, "ranges"].split(","):
			a, b = map(int, r.split("-"))
			full[a - 1:b] = True  # embedding row j is residue j + 1
		rows = torch.arange(int(bank.mask[i].sum())) if regions[i] is None \
			else torch.as_tensor(regions[i])
		masks[i, :len(rows)] = full[rows.clamp(max=len(full) - 1)]
		has[i] = True
	return masks, has


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--run", required=True)
	p.add_argument("--which", default="best")
	p.add_argument("--dbd", default="metadata/protein_dbd.tsv")
	p.add_argument("--per-experiment", type=int, default=64)
	p.add_argument("--batch-size", type=int, default=8)
	p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	args = p.parse_args()

	model, bank, cfg, meta = load_run(args.run, args.which, args.device)
	blocks = {k: b for k, b in model.fusions.items() if hasattr(b, "q")}
	if not blocks:
		raise SystemExit("no attention blocks in this run ({})".format(model.fusion))
	d = cfg["data"]
	trim = model.trimming
	dbd, has_dbd = dbd_masks(args.dbd, meta["proteins"], bank)
	dbd, has_dbd = dbd.to(args.device), has_dbd.to(args.device)

	recs = []
	current = {}

	def hook(name, block):
		orig = block.forward

		def fwd(X, P, P_mask, return_attention=False):
			h, w = orig(X, P, P_mask, return_attention=True)
			w = w[:, :, trim:w.shape[2] - trim].float()  # (B, H, Lq, T)
			T = P_mask.sum(1).float()  # (B,)
			ent = -(w * torch.log(w.clamp_min(1e-30))).sum(-1)  # (B, H, Lq)
			mean_w = w.mean(2, keepdim=True)
			tv = 0.5 * (w - mean_w).abs().sum(-1).mean(-1)  # (B, H)
			prot = current["protein"]
			dm = dbd[prot][:, None, None, :].float()
			mass = (w * dm).sum(-1).mean(-1)  # (B, H)
			frac = dbd[prot].float().sum(1) / T
			am = w.argmax(-1).float()  # (B, H, Lq)
			last = (T - 1)[:, None, None]
			rel = (am / last.clamp_min(1)).mean(-1)
			term = ((am == 0) | (am == last)).float().mean(-1)
			for bi in range(w.shape[0]):
				for hi in range(w.shape[1]):
					recs.append({"exp": int(current["exp"][bi]), "block": name,
						"head": hi,
						"norm_entropy": (ent[bi, hi].mean() / torch.log(T[bi])).item(),
						"eff_residues": (ent[bi, hi].exp().mean() / T[bi]).item(),
						"max_weight": w[bi, hi].max(-1).values.mean().item(),
						"uniform_weight": (1 / T[bi]).item(),
						"position_tv": tv[bi, hi].item(),
						"argmax_rel_pos": rel[bi, hi].item(),
						"argmax_terminal": term[bi, hi].item(),
						"dbd_mass": mass[bi, hi].item() if has_dbd[prot[bi]] else numpy.nan,
						"dbd_fraction": frac[bi].item() if has_dbd[prot[bi]] else numpy.nan})
			return h if not return_attention else (h, w)
		block.forward = fwd

	for name, block in blocks.items():
		hook(name, block)

	rows_meta = []
	for split in ("train", "heldout"):
		try:
			ds = MultiTFDataset(d["prepared_dir"], d["genome_dir"], d["test_chroms"],
				splits=(split,), jitter=False, reverse_complement=False,
				split_file=d["split_file"])
		except ValueError:
			continue
		rng = numpy.random.default_rng(0)
		idx = []
		for e in range(len(ds.experiments)):
			rows = numpy.where((ds.exp == e) & (ds.label == 1))[0]
			idx += list(rng.choice(rows, min(len(rows), args.per_experiment),
				replace=False))
		loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx),
			batch_size=args.batch_size, num_workers=4)
		start = len(recs)
		with torch.no_grad():
			for batch in loader:
				current["protein"] = batch["protein"].to(args.device)
				current["exp"] = batch["exp"]
				P, P_mask = bank(current["protein"])
				X = batch["X"].to(args.device)
				X_ctl = batch["X_ctl"].to(args.device) if "X_ctl" in batch else None
				model(X, X_ctl, P, P_mask)
		for r in recs[start:]:
			name = ds.experiments[r["exp"]]
			info = ds.index["experiments"][name]
			r.update({"experiment": name, "tf": info["tf"], "tf_split": split})

	df = pandas.DataFrame(recs).drop(columns="exp")
	df["dbd_enrichment"] = df.dbd_mass / df.dbd_fraction
	out = df.groupby(["experiment", "tf", "tf_split", "block", "head"]).mean() \
		.reset_index()
	path = os.path.join(args.run, "attention_spread.tsv")
	out.to_csv(path, sep="\t", index=False)
	cols = ["norm_entropy", "eff_residues", "max_weight", "uniform_weight",
		"position_tv", "argmax_rel_pos", "argmax_terminal", "dbd_mass",
		"dbd_fraction", "dbd_enrichment"]
	print(out.groupby("block")[cols].median().round(4).to_string())
	print(out.groupby("tf_split")[cols].median().round(4).to_string())
	print("wrote", path)


if __name__ == "__main__":
	main()
