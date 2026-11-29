"""Data tests. These run against the toy dataset:

    python scripts/make_toy_data.py data/toy
    python -m bindtrack.prepare --config configs/toy.yaml
"""

import os

import numpy
import pandas
import pytest
import torch
from tangermeme.io import extract_loci

from bindtrack.config import load_config
from bindtrack.data import MultiTFDataset, PeakNegativeSampler, fixed_subset
from bindtrack.prepare import overlaps

CFG = "configs/toy.yaml"
needs_toy = pytest.mark.skipif(
	not os.path.exists(CFG) or not os.path.exists("data/toy/prepared/index.json"),
	reason="toy data not prepared")


def test_overlaps():
	iv = pandas.DataFrame({"chrom": ["c", "c", "d"], "start": [100, 150, 0],
		"end": [400, 200, 10]})
	hit = overlaps(["c", "c", "c", "c", "d", "e"], [95, 100, 399, 400, 5, 5],
		iv, pad=0)
	assert hit.tolist() == [False, True, True, False, True, False]
	assert overlaps(["c"], [95], iv, pad=5).tolist() == [True]


@pytest.fixture(scope="module")
def ds():
	d = load_config(CFG)["data"]
	return MultiTFDataset(d["prepared_dir"], d["genome_dir"],
		d["training_chroms"], jitter=False, reverse_complement=False), d


@needs_toy
def test_item_matches_extract_loci(ds):
	"""Unjittered examples equal what bpnet-lite's loader would extract directly."""
	ds, d = ds
	manifest = pandas.read_csv(d["manifest"], sep="\t").set_index("name")
	for i in [0, 5, len(ds) // 2, len(ds) - 1]:
		item = ds[i]
		row = manifest.loc[ds.experiments[item["exp"]]]
		bed = pandas.DataFrame({"chrom": [ds.chrom[i]], "start": [ds.center[i]],
			"end": [ds.center[i] + 1]})
		X, y, ctl = extract_loci(bed, d["fasta"],
			signals=[row["signal_plus"], row["signal_minus"]],
			in_signals=[row["control_plus"], row["control_minus"]],
			in_window=2114, out_window=1000, max_jitter=0)
		torch.testing.assert_close(item["X"], X[0].float())
		torch.testing.assert_close(item["y"], y[0].float())
		torch.testing.assert_close(item["X_ctl"], ctl[0].float())


@needs_toy
def test_jitter_and_reverse_complement_stay_aligned(ds):
	ds, d = ds
	aug = MultiTFDataset(d["prepared_dir"], d["genome_dir"], d["training_chroms"],
		jitter=True, reverse_complement=True)
	i = int(numpy.where(aug.label == 1)[0][0])
	torch.manual_seed(0)
	for _ in range(20):
		item = aug[i]
		X = item["X"]
		if not torch.equal(X, ds[i]["X"]):
			# Recover the shift/strand from the sequence and check the signal agrees.
			base = ds.genome.one_hot(ds.chrom[i], ds.center[i] - 1057 - 128,
				ds.center[i] + 1057 + 128)
			base = torch.from_numpy(base)
			sig = torch.from_numpy(numpy.array(ds._array(item["exp"], "signal")[ds.row[i]]))
			found = False
			for j in range(256):
				w = base[:, j:j+2114]
				if torch.equal(X, w):
					torch.testing.assert_close(item["y"], sig[:, j:j+1000])
					found = True
				elif torch.equal(X, torch.flip(w, [0, 1])):
					torch.testing.assert_close(item["y"],
						torch.flip(sig[:, j:j+1000], [0, 1]))
					found = True
				if found:
					break
			assert found


@needs_toy
def test_sampler_epoch(ds):
	ds, _ = ds
	s = PeakNegativeSampler(ds, negative_ratio=0.5, seed=1)
	idx = numpy.array(list(iter(s)))
	n_peaks = (ds.label == 1).sum()
	assert len(idx) == len(s) == n_peaks + int(n_peaks * 0.5)
	assert (ds.label[idx] == 1).sum() == n_peaks
	assert len(set(idx[ds.label[idx] == 1])) == n_peaks
	s.set_epoch(1)
	assert not numpy.array_equal(idx, numpy.array(list(iter(s))))

	capped = PeakNegativeSampler(ds, 0.0, peaks_per_experiment_per_epoch=10)
	idx = numpy.array(list(iter(capped)))
	assert len(idx) == 10 * len(ds.experiments)


@needs_toy
def test_fixed_subset(ds):
	ds, _ = ds
	sub = fixed_subset(ds, 20, 0.5)
	labels = ds.label[sub.indices]
	assert (labels == 1).sum() == 20 * len(ds.experiments)
	assert (labels == 0).sum() == 10 * len(ds.experiments)
