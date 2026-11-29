"""Forward pass, loss and streaming evaluation shared by train and evaluate.

The loss and metrics come from bpnet-lite: `_mixture_loss` (multinomial NLL on
peaks + log1p MSE on counts) and `calculate_performance_measures`.
"""

import contextlib

import numpy
import torch
from bpnetlite.losses import _mixture_loss
from bpnetlite.performance import calculate_performance_measures, pearson_corr, \
	spearman_corr


def autocast(device, dtype):
	if dtype in (None, "float32", torch.float32):
		return contextlib.nullcontext()
	dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
	return torch.autocast(device_type=torch.device(device).type, dtype=dtype)


def forward(model, bank, batch, device, dtype, protein_override=None):
	X = batch["X"].to(device, non_blocking=True)
	X_ctl = batch["X_ctl"].to(device, non_blocking=True) if "X_ctl" in batch else None
	prot = batch["protein"] if protein_override is None else protein_override
	P, P_mask = bank(prot.to(device))
	with autocast(device, dtype):
		logits, logcounts = model(X, X_ctl, P, P_mask)
	# Losses are always computed in float32: lgamma/log-softmax lose too much
	# precision in bfloat16.
	return logits.float(), logcounts.float()


def loss(batch, logits, logcounts, count_loss_weight, device):
	y = batch["y"].to(device, non_blocking=True)
	labels = batch["label"].to(device)
	if not (labels == 1).any():
		labels = None  # an all-negative batch: fall back to all examples
	return _mixture_loss(y, logits, logcounts, count_loss_weight, labels)


def average_precision(scores, labels):
	order = numpy.argsort(-scores, kind="stable")
	labels = labels[order]
	if labels.sum() == 0:
		return float("nan")
	tp = numpy.cumsum(labels)
	precision = tp / numpy.arange(1, len(labels) + 1)
	return float((precision * labels).sum() / labels.sum())


@torch.no_grad()
def evaluate(model, bank, loader, device, dtype, count_loss_weight,
	protein_override_fn=None):
	"""Returns (summary dict, per-example dict of numpy arrays).

	Profile metrics are computed on peaks only. Count metrics use peaks and
	negatives, as in bpnet-lite.
	"""
	model.eval()
	rec = {k: [] for k in ["exp", "label", "pred_logcount", "true_count",
		"profile_pearson", "profile_pearson_smooth", "profile_jsd",
		"profile_mnll"]}
	tot_prof, tot_count, n_peak_batches, n_batches = 0.0, 0.0, 0, 0

	for batch in loader:
		override = None if protein_override_fn is None else \
			protein_override_fn(batch["protein"])
		logits, logcounts = forward(model, bank, batch, device, dtype, override)
		y = batch["y"].to(device)
		labels = batch["label"].to(device)

		prof_l, count_l, _ = _mixture_loss(y, logits, logcounts,
			count_loss_weight, labels if (labels == 1).any() else None)
		if (labels == 1).any():
			tot_prof += prof_l.item()
			n_peak_batches += 1
		tot_count += count_l.item()
		n_batches += 1

		peak = labels == 1
		pp = numpy.full(len(labels), numpy.nan)
		pj, pm, ps = pp.copy(), pp.copy(), pp.copy()
		if peak.any():
			m = calculate_performance_measures(logits[peak].cpu(), y[peak].cpu(),
				logcounts[peak].cpu(), measures=["profile_pearson",
				"profile_jsd", "profile_mnll"])
			# Also with the observed profile smoothed (Gaussian, sigma 7, width
			# 81; bpnet-lite's smooth_true option). Raw per-base counts are
			# sparse, so this is closer to the numbers BPNet papers report.
			sm = calculate_performance_measures(logits[peak].cpu(), y[peak].cpu(),
				logcounts[peak].cpu(), kernel_sigma=7, kernel_width=81,
				smooth_true=True, measures=["profile_pearson"])
			# (n, strands) -> mean over strands
			pk = peak.cpu().numpy()
			pp[pk] = m["profile_pearson"].nanmean(1).numpy()
			ps[pk] = sm["profile_pearson"].nanmean(1).numpy()
			pj[pk] = m["profile_jsd"].nanmean(1).numpy()
			pm[pk] = m["profile_mnll"].nanmean(1).numpy()

		rec["exp"].append(batch["exp"].numpy())
		rec["label"].append(batch["label"].numpy())
		rec["pred_logcount"].append(logcounts[:, 0].cpu().numpy())
		rec["true_count"].append(y.sum(dim=(1, 2)).cpu().numpy())
		rec["profile_pearson"].append(pp)
		rec["profile_pearson_smooth"].append(ps)
		rec["profile_jsd"].append(pj)
		rec["profile_mnll"].append(pm)

	rec = {k: numpy.concatenate(v) for k, v in rec.items()}
	summary = summarize(rec)
	summary["profile_loss"] = tot_prof / max(n_peak_batches, 1)
	summary["count_loss"] = tot_count / max(n_batches, 1)
	summary["loss"] = summary["profile_loss"] + count_loss_weight * summary["count_loss"]
	return summary, rec


def summarize(rec, mask=None):
	if mask is not None:
		rec = {k: v[mask] for k, v in rec.items()}
	pred = torch.tensor(rec["pred_logcount"])[None]
	true = torch.log(torch.tensor(rec["true_count"]) + 1)[None]
	peak = rec["label"] == 1
	out = {
		"n": int(len(rec["label"])), "n_peaks": int(peak.sum()),
		"profile_pearson": float(numpy.nanmean(rec["profile_pearson"][peak]))
			if peak.any() else float("nan"),
		"profile_pearson_smooth": float(numpy.nanmean(
			rec["profile_pearson_smooth"][peak])) if peak.any() else float("nan"),
		"profile_jsd": float(numpy.nanmean(rec["profile_jsd"][peak]))
			if peak.any() else float("nan"),
		# Over peaks and negatives (bpnet-lite's convention); this rewards
		# separating peaks from background.
		"count_pearson": float(pearson_corr(pred, true)[0]) if len(peak) > 2
			else float("nan"),
		# Over peaks only: how well peak strength is ranked.
		"count_pearson_peaks": float(pearson_corr(pred[:, peak],
			true[:, peak])[0]) if peak.sum() > 2 else float("nan"),
		"count_spearman": float(spearman_corr(pred, true)[0]) if len(peak) > 2
			else float("nan"),
		"peak_auprc": average_precision(rec["pred_logcount"], peak.astype(float)),
	}
	return out
