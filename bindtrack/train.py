"""Train BindTrack.

    python -m bindtrack.train --config configs/example.yaml

This follows bpnet-lite's `BPNet.fit` and `bpnet fit`: Adam with lr 1e-3, grad-norm
clipping at 1, ReduceLROnPlateau(0.5, patience 5), early stopping on validation
loss, and a count-loss weight equal to the mean per-strand peak count. It differs
in three ways: losses are computed in float32 outside autocast, backward runs
outside autocast, and validation streams over a DataLoader instead of holding
the whole validation set in memory.
"""

import argparse
import json
import os
import shutil
import time

import numpy
import torch
from bpnetlite.logging import Logger

from . import engine
from .config import DEFAULTS, _merge, load_config
from .data import MultiTFDataset, PeakNegativeSampler, fixed_subset, \
	load_protein_embeddings
from .model import BindTrack, ProteinBank, dbd_regions


def build_model(cfg, protein_dim, use_controls):
	m, d = cfg["model"], cfg["data"]
	return BindTrack(protein_dim=protein_dim, n_filters=m["n_filters"],
		n_layers=m["n_layers"], n_outputs=2,
		n_control_tracks=2 if use_controls else 0,
		trimming=(d["in_window"] - d["out_window"]) // 2, fusion=m["fusion"],
		fusion_after=m["fusion_after"], d_model=m["d_model"],
		n_heads=m["n_heads"], attn_dropout=m["attn_dropout"],
		ffn_mult=m["ffn_mult"], film_hidden=m["film_hidden"],
		query_pool=m["query_pool"])


def build_bank(cfg, proteins):
	d, t = cfg["data"], cfg["train"]
	embs = load_protein_embeddings(d["embedding_dir"], proteins)
	regions = None
	if d["protein_region"] == "dbd":
		regions = dbd_regions(d["dbd_table"], proteins, [e.shape[0] for e in embs],
			d["dbd_flank"])
	elif d["protein_region"] != "full":
		raise ValueError("unknown protein_region: {}".format(d["protein_region"]))
	bank = ProteinBank(embs, dtype=getattr(torch, t["protein_dtype"]),
		regions=regions, residue_dropout=t["residue_dropout"])
	bank.regions = regions
	return bank


def mean_peak_count(ds, max_per_exp=5000, seed=0):
	"""bpnet-lite's default count_loss_weight: mean per-strand total count in peaks."""
	rng = numpy.random.default_rng(seed)
	J, W = ds.max_jitter, ds.out_window
	totals = []
	for e in range(len(ds.experiments)):
		rows = ds.row[(ds.exp == e) & (ds.label == 1)]
		if len(rows) > max_per_exp:
			rows = numpy.sort(rng.choice(rows, max_per_exp, replace=False))
		sig = ds._array(e, "signal")[rows][:, :, J:J+W].astype(numpy.float64)
		totals.append(sig.sum(-1).mean(1))
	return float(numpy.concatenate(totals).mean())


def make_loader(ds, cfg, sampler=None, shuffle=False):
	t = cfg["train"]
	return torch.utils.data.DataLoader(ds, batch_size=t["batch_size"],
		sampler=sampler, shuffle=shuffle, num_workers=t["num_workers"],
		pin_memory=t["device"].startswith("cuda"),
		persistent_workers=t["num_workers"] > 0)


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--config", required=True)
	p.add_argument("--max-steps-per-epoch", type=int, default=None,
		help="debugging: cut each epoch short")
	args = p.parse_args()

	cfg = load_config(args.config)
	d, t = cfg["data"], cfg["train"]
	torch.manual_seed(t["seed"])
	numpy.random.seed(t["seed"])
	torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
	device = t["device"]
	if device.startswith("cuda") and not torch.cuda.is_available():
		raise RuntimeError("CUDA requested but not available; set train.device")

	run_dir = t["run_dir"]
	os.makedirs(run_dir, exist_ok=True)
	shutil.copy(args.config, os.path.join(run_dir, "config.yaml"))

	train_ds = MultiTFDataset(d["prepared_dir"], d["genome_dir"],
		d["training_chroms"], splits=("train",), experiments=t["experiments"],
		jitter=True, split_file=d["split_file"],
		reverse_complement=t["reverse_complement"])
	valid_full = MultiTFDataset(d["prepared_dir"], d["genome_dir"],
		d["validation_chroms"], splits=("train",), experiments=t["experiments"],
		jitter=False, split_file=d["split_file"],
		reverse_complement=False)
	valid_ds = fixed_subset(valid_full, t["max_valid_examples_per_experiment"],
		t["negative_ratio"], seed=t["seed"])
	proteins = train_ds.index["proteins"]

	sampler = PeakNegativeSampler(train_ds, t["negative_ratio"],
		t["peaks_per_experiment_per_epoch"], seed=t["seed"])
	train_loader = make_loader(train_ds, cfg, sampler=sampler)
	valid_loader = make_loader(valid_ds, cfg)

	clw = t["count_loss_weight"]
	if clw == "auto":
		clw = mean_peak_count(train_ds)
	print("experiments: {} train TFs | train examples/epoch {} | valid {} | "
		"count_loss_weight {:.4g}".format(len(train_ds.experiments), len(sampler),
		len(valid_ds), clw), flush=True)

	bank = build_bank(cfg, proteins).to(device)
	if bank.regions is not None:
		print("protein_region dbd: {} of {} proteins cropped, mean length {:.0f}".format(
			sum(r is not None for r in bank.regions), len(proteins),
			bank.mask.sum(1).float().mean().item()))
	model = build_model(cfg, bank.dim, train_ds.use_controls).to(device)
	if cfg["model"]["warm_start_bpnet"]:
		bp = torch.load(cfg["model"]["warm_start_bpnet"], map_location="cpu",
			weights_only=False)
		print("warm start:", model.load_bpnet_trunk(bp))
	print("parameters: {:,}".format(sum(p.numel() for p in model.parameters())))

	optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"],
		weight_decay=t["weight_decay"])
	scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
		factor=0.5, patience=5, threshold=0.0001, min_lr=0.0001) \
		if t["scheduler"] else None

	meta = {"proteins": proteins, "count_loss_weight": clw,
		"use_controls": train_ds.use_controls, "protein_dim": bank.dim}
	with open(os.path.join(run_dir, "meta.json"), "w") as f:
		json.dump(meta, f, indent=2)

	logger = Logger(["epoch", "step", "train_time", "valid_time", "lr",
		"train_profile_loss", "train_count_loss", "valid_loss",
		"valid_profile_loss", "valid_count_loss", "valid_profile_pearson",
		"valid_profile_jsd", "valid_count_pearson", "valid_peak_auprc", "saved"],
		verbose=True)
	logger.start()

	def save(path):
		torch.save({"model": model.state_dict(), "config": cfg, "meta": meta},
			path)

	best, since_best, step = float("inf"), 0, 0
	for epoch in range(t["max_epochs"]):
		sampler.set_epoch(epoch)
		model.train()
		bank.train()
		tic = time.time()
		run_p, run_c, n = 0.0, 0.0, 0
		for i, batch in enumerate(train_loader):
			if args.max_steps_per_epoch and i >= args.max_steps_per_epoch:
				break
			logits, logcounts = engine.forward(model, bank, batch, device,
				t["dtype"])
			prof_l, count_l, loss = engine.loss(batch, logits, logcounts, clw,
				device)
			optimizer.zero_grad(set_to_none=True)
			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
			optimizer.step()
			run_p += prof_l.item()
			run_c += count_l.item()
			n += 1
			step += 1
		train_time = time.time() - tic

		tic = time.time()
		bank.eval()
		summary, _ = engine.evaluate(model, bank, valid_loader, device,
			t["dtype"], clw)
		valid_time = time.time() - tic

		improved = summary["loss"] < best
		logger.add([epoch, step, round(train_time, 1), round(valid_time, 1),
			optimizer.param_groups[0]["lr"], run_p / max(n, 1),
			run_c / max(n, 1), summary["loss"], summary["profile_loss"],
			summary["count_loss"], summary["profile_pearson"],
			summary["profile_jsd"], summary["count_pearson"],
			summary["peak_auprc"], improved])
		logger.save(os.path.join(run_dir, "log.tsv"))

		if improved:
			best, since_best = summary["loss"], 0
			save(os.path.join(run_dir, "best.pt"))
		else:
			since_best += 1
		if scheduler is not None:
			scheduler.step(summary["loss"])
		if t["early_stopping"] and since_best >= t["early_stopping"]:
			print("early stopping at epoch", epoch)
			break

	save(os.path.join(run_dir, "final.pt"))


def load_run(run_dir, which="best", device="cpu"):
	"""Rebuild (model, bank, cfg, meta) from a run directory."""
	ckpt = torch.load(os.path.join(run_dir, "{}.pt".format(which)),
		map_location="cpu", weights_only=False)
	# Runs saved before an option existed get its default.
	cfg, meta = _merge(DEFAULTS, ckpt["config"]), ckpt["meta"]
	bank = build_bank(cfg, meta["proteins"])
	model = build_model(cfg, meta["protein_dim"], meta["use_controls"])
	model.load_state_dict(ckpt["model"])
	return model.to(device).eval(), bank.to(device).eval(), cfg, meta


if __name__ == "__main__":
	main()
