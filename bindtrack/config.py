"""YAML config loading with defaults. See configs/example.yaml for documentation."""

import copy

import yaml

DEFAULTS = {
	"data": {
		"manifest": None,
		"fasta": None,
		"genome_dir": None,
		"prepared_dir": None,
		"embedding_dir": None,
		# "dbd": keep only annotated DNA-binding-domain residues (+/- dbd_flank)
		# of each protein; proteins without an annotated DBD stay whole.
		"protein_region": "full",
		"dbd_table": "metadata/protein_dbd.tsv",
		"dbd_flank": 20,
		# TSV (name, split) overriding the prepared index's train/heldout
		# split, e.g. a cross-validation fold (scripts/make_cv_folds.py).
		"split_file": None,
		"in_window": 2114,
		"out_window": 1000,
		"max_jitter": 128,
		"summits": True,
		"use_controls": True,
		"exclusion_lists": None,
		"background_negatives": None,
		"background_negatives_per_experiment": 20000,
		"signal_dtype": "float32",  # uint16 halves disk use for integer read counts
		"other_tf_negatives": 10000,
		"max_peaks_per_experiment": None,
		"training_chroms": None,
		"validation_chroms": ["chr8", "chr10"],
		"test_chroms": ["chr1", "chr3", "chr6"],
	},
	"model": {
		"n_filters": 64,
		"n_layers": 8,
		"fusion": "crossattn",
		"fusion_after": None,
		"d_model": 128,
		"n_heads": 4,
		"attn_dropout": 0.0,
		"ffn_mult": 2,
		"film_hidden": 256,
		"query_pool": 1,
		"warm_start_bpnet": None,
	},
	"train": {
		"run_dir": "runs/default",
		"batch_size": 64,
		"lr": 0.001,
		"weight_decay": 0.0,
		"max_epochs": 50,
		"early_stopping": 10,
		"scheduler": True,
		"negative_ratio": 0.333,
		"peaks_per_experiment_per_epoch": None,
		"count_loss_weight": "auto",
		"reverse_complement": True,
		"dtype": "float32",
		"device": "cuda",
		"num_workers": 4,
		"max_valid_examples_per_experiment": 2000,
		"protein_dtype": "float16",
		"residue_dropout": 0.0,
		"seed": 0,
		"experiments": None,  # restrict training to these manifest names
	},
}

# Chromosomes not used anywhere by default (unplaced contigs, chrY, chrM).
AUTOSOMES_X = ["chr{}".format(i) for i in range(1, 23)] + ["chrX"]


def _merge(base, override):
	out = copy.deepcopy(base)
	for k, v in (override or {}).items():
		if isinstance(v, dict) and isinstance(out.get(k), dict):
			out[k] = _merge(out[k], v)
		else:
			if k not in out:
				raise KeyError("unknown config key: {}".format(k))
			out[k] = v
	return out


def load_config(path):
	with open(path) as f:
		cfg = _merge(DEFAULTS, yaml.safe_load(f))
	d = cfg["data"]
	if d["training_chroms"] is None:
		held = set(d["validation_chroms"]) | set(d["test_chroms"])
		d["training_chroms"] = [c for c in AUTOSOMES_X if c not in held]
	overlap = (set(d["training_chroms"]) & set(d["validation_chroms"])) | \
		(set(d["training_chroms"]) & set(d["test_chroms"])) | \
		(set(d["validation_chroms"]) & set(d["test_chroms"]))
	if overlap:
		raise ValueError("chromosome splits overlap: {}".format(sorted(overlap)))
	return cfg
