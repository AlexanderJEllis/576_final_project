"""Multi-TF datasets and the BPNet-style peak/negative sampler.

An example is (experiment, locus). Sequence comes from the shared genome store,
signal/control windows from that experiment's prepared arrays, and the protein
from its embedding. Jitter and reverse-complement follow bpnet-lite's
`PeakNegativeSampler`: peaks get a random jitter, negatives are centred, and
reverse complement flips the one-hot, the controls and the signals along both
the strand and position axes.
"""

import json
import os

import numpy
import pandas
import torch

from .genome import Genome


def load_index(prepared_dir, split_file=None):
	"""The prepared index. split_file (TSV with columns name, split) overrides
	each experiment's train/heldout split, e.g. for cross-validation folds
	(scripts/make_cv_folds.py); experiments it does not list are dropped."""
	with open(os.path.join(prepared_dir, "index.json")) as f:
		index = json.load(f)
	if split_file:
		s = pandas.read_csv(split_file, sep="\t").set_index("name")["split"]
		bad = set(s) - {"train", "heldout"}
		if bad:
			raise ValueError("split must be train/heldout, got {}".format(bad))
		index["experiments"] = {n: dict(e, split=s[n]) for n, e in
			index["experiments"].items() if n in s.index}
	return index


def load_protein_embeddings(embedding_dir, proteins):
	return [torch.load(os.path.join(embedding_dir, "{}.pt".format(p)),
		map_location="cpu").float() for p in proteins]


class MultiTFDataset(torch.utils.data.Dataset):
	"""Examples from every selected experiment on the selected chromosomes.

	Parameters
	----------
	prepared_dir, genome_dir: str
	chroms: list[str]
	splits: tuple of {"train", "heldout"}
		Which TF split(s) to include.
	experiments: list[str] or None
		Restrict to these experiment names.
	split_file: str or None
		Override the index's train/heldout splits (see `load_index`).
	jitter, reverse_complement: bool
		Augmentation; switch both off for validation and testing.
	"""

	def __init__(self, prepared_dir, genome_dir, chroms, splits=("train",),
		experiments=None, jitter=True, reverse_complement=True, split_file=None):
		self.index = load_index(prepared_dir, split_file)
		self.prepared_dir = prepared_dir
		self.genome = Genome(genome_dir)
		self.in_window = self.index["in_window"]
		self.out_window = self.index["out_window"]
		self.max_jitter = self.index["max_jitter"]
		self.use_controls = self.index["use_controls"]
		self.jitter = jitter
		self.reverse_complement = reverse_complement

		protein_ids = {p: i for i, p in enumerate(self.index["proteins"])}
		names = [n for n, e in self.index["experiments"].items()
			if e["split"] in splits and (experiments is None or n in experiments)]
		if not names:
			raise ValueError("no experiments selected")
		self.experiments = names
		self.exp_protein = numpy.array([protein_ids[
			self.index["experiments"][n]["protein"]] for n in names])

		chrom_set = set(chroms)
		cols = {k: [] for k in ["exp", "row", "chrom", "center", "label", "kind"]}
		for e, n in enumerate(names):
			loci = pandas.read_csv(os.path.join(prepared_dir, n, "loci.tsv"),
				sep="\t", dtype={"chrom": str})
			rows = numpy.where(loci["chrom"].isin(chrom_set))[0]
			cols["exp"].append(numpy.full(len(rows), e, dtype=numpy.int32))
			cols["row"].append(rows.astype(numpy.int64))
			for k in ["chrom", "center", "label", "kind"]:
				cols[k].append(loci[k].values[rows])
		for k, v in cols.items():
			setattr(self, k, numpy.concatenate(v))
		self._arrays = {}

	def __len__(self):
		return len(self.exp)

	def __getstate__(self):
		state = self.__dict__.copy()
		state["_arrays"] = {}
		return state

	def _array(self, e, kind):
		key = (e, kind)
		if key not in self._arrays:
			self._arrays[key] = numpy.load(os.path.join(self.prepared_dir,
				self.experiments[e], kind + ".npy"), mmap_mode="r")
		return self._arrays[key]

	def __getitem__(self, i):
		e, r, J = int(self.exp[i]), int(self.row[i]), self.max_jitter
		label = int(self.label[i])

		j = J
		if self.jitter and label == 1 and J > 0:
			j = int(torch.randint(2 * J, (1,)))

		start = int(self.center[i]) - self.in_window // 2 - J + j
		X = self.genome.one_hot(self.chrom[i], start, start + self.in_window)
		y = numpy.array(self._array(e, "signal")[r][:, j:j+self.out_window],
			dtype=numpy.float32)
		item = {"X": torch.from_numpy(X), "y": torch.from_numpy(y)}
		if self.use_controls:
			ctl = numpy.array(self._array(e, "control")[r][:, j:j+self.in_window],
				dtype=numpy.float32)
			item["X_ctl"] = torch.from_numpy(ctl)

		if self.reverse_complement and int(torch.randint(2, (1,))) == 1:
			for k in ("X", "y", "X_ctl"):
				if k in item:
					item[k] = torch.flip(item[k], [0, 1])

		item.update(label=label, protein=int(self.exp_protein[e]), exp=e)
		return item


class PeakNegativeSampler(torch.utils.data.Sampler):
	"""Each epoch visits every peak once (optionally capped per experiment) and
	adds `negative_ratio` x n_peaks negatives drawn uniformly, as bpnet-lite does."""

	def __init__(self, dataset, negative_ratio=0.333,
		peaks_per_experiment_per_epoch=None, seed=0):
		self.negative_ratio = negative_ratio
		self.cap = peaks_per_experiment_per_epoch
		self.seed = seed
		self.epoch = 0
		self.neg_idx = numpy.where(dataset.label == 0)[0]
		peaks = numpy.where(dataset.label == 1)[0]
		self.peaks_by_exp = [peaks[dataset.exp[peaks] == e]
			for e in range(len(dataset.experiments))]

	def set_epoch(self, epoch):
		self.epoch = epoch

	def _draw(self):
		rng = numpy.random.default_rng((self.seed, self.epoch))
		peaks = []
		for p in self.peaks_by_exp:
			if self.cap and len(p) > self.cap:
				p = rng.choice(p, self.cap, replace=False)
			peaks.append(p)
		peaks = numpy.concatenate(peaks)
		n_neg = int(len(peaks) * self.negative_ratio)
		negs = rng.choice(self.neg_idx, n_neg, replace=n_neg > len(self.neg_idx)) \
			if len(self.neg_idx) and n_neg else numpy.array([], dtype=int)
		idx = numpy.concatenate([peaks, negs])
		rng.shuffle(idx)
		return idx

	def __iter__(self):
		return iter(self._draw().tolist())

	def __len__(self):
		n = sum(min(len(p), self.cap) if self.cap else len(p)
			for p in self.peaks_by_exp)
		return n + int(n * self.negative_ratio)


def fixed_subset(dataset, max_per_experiment, negative_ratio, seed=0):
	"""A deterministic evaluation subset: up to `max_per_experiment` peaks per
	experiment, plus negatives at `negative_ratio`."""
	rng = numpy.random.default_rng(seed)
	n_neg = None if max_per_experiment is None else \
		int(max_per_experiment * negative_ratio)
	idx = []
	for e in range(len(dataset.experiments)):
		for label, n in ((1, max_per_experiment), (0, n_neg)):
			pool = numpy.where((dataset.exp == e) & (dataset.label == label))[0]
			if n is not None and len(pool) > n:
				pool = numpy.sort(rng.choice(pool, n, replace=False))
			idx.append(pool)
	return torch.utils.data.Subset(dataset, numpy.concatenate(idx).tolist())
