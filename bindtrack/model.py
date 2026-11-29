"""BindTrack: a protein-conditioned BPNet.

The DNA trunk and the profile/count heads are the modules of
`bpnetlite.bpnet.BPNet`, held as `self.bpnet`. BindTrack adds fusion blocks that
inject per-residue protein embeddings between the dilated residual layers.

forward() repeats the 20 lines of `BPNet.forward` with fusion calls between
layers. That copy is the only place that could drift from bpnet-lite.
`tests/test_model.py` checks that `fusion="none"`, and a cross-attention model at
initialisation (zero gates), give the same outputs as `BPNet.forward`.
"""

import torch
from torch import nn
from torch.nn import functional as F

from bpnetlite.bpnet import BPNet


class CrossAttentionFusion(nn.Module):
	"""DNA positions (queries) attend over protein residues (keys/values).

	Pre-norm, multi-head, with a tanh gate initialised to zero (Flamingo-style)
	so that at initialisation the block is the identity and the model is
	exactly a BPNet. A gated position-wise feed-forward follows the attention.
	"""

	def __init__(self, n_filters, protein_dim, d_model=128, n_heads=4,
		dropout=0.0, ffn_mult=2):
		super().__init__()
		if d_model % n_heads != 0:
			raise ValueError("d_model must be divisible by n_heads")

		self.n_heads = n_heads
		self.dropout = dropout
		self.norm_q = nn.LayerNorm(n_filters)
		self.norm_kv = nn.LayerNorm(protein_dim)
		self.q = nn.Linear(n_filters, d_model)
		self.k = nn.Linear(protein_dim, d_model)
		self.v = nn.Linear(protein_dim, d_model)
		self.out = nn.Linear(d_model, n_filters)
		self.attn_gate = nn.Parameter(torch.zeros(1))

		self.ffn = None
		if ffn_mult:
			self.ffn = nn.Sequential(nn.LayerNorm(n_filters),
				nn.Linear(n_filters, ffn_mult * n_filters), nn.GELU(),
				nn.Linear(ffn_mult * n_filters, n_filters))
			self.ffn_gate = nn.Parameter(torch.zeros(1))

	def _heads(self, x):
		b, n, d = x.shape
		return x.view(b, n, self.n_heads, d // self.n_heads).transpose(1, 2)

	def forward(self, X, P, P_mask, return_attention=False):
		"""X: (B, F, L) DNA features; P: (B, T, E); P_mask: (B, T), True = residue."""

		h = X.transpose(1, 2)
		kv = self.norm_kv(P)
		q = self._heads(self.q(self.norm_q(h)))
		k = self._heads(self.k(kv))
		v = self._heads(self.v(kv))
		mask = P_mask[:, None, None, :]

		if return_attention:
			scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
			weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
			a = weights @ v
		else:
			a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
				dropout_p=self.dropout if self.training else 0.0)

		a = a.transpose(1, 2).reshape(h.shape[0], h.shape[1], -1)
		h = h + torch.tanh(self.attn_gate) * self.out(a)
		if self.ffn is not None:
			h = h + torch.tanh(self.ffn_gate) * self.ffn(h)

		h = h.transpose(1, 2)
		return (h, weights) if return_attention else h


class FiLMFusion(nn.Module):
	"""Baseline fusion: masked-mean-pool the protein, predict a per-filter scale and
	shift. The last layer is zero-initialised, so the block starts as the identity."""

	def __init__(self, n_filters, protein_dim, hidden=256):
		super().__init__()
		self.mlp = nn.Sequential(nn.LayerNorm(protein_dim),
			nn.Linear(protein_dim, hidden), nn.GELU(),
			nn.Linear(hidden, 2 * n_filters))
		nn.init.zeros_(self.mlp[-1].weight)
		nn.init.zeros_(self.mlp[-1].bias)

	def forward(self, X, P, P_mask):
		m = P_mask.unsqueeze(-1).to(P.dtype)
		pooled = (P * m).sum(1) / m.sum(1).clamp(min=1)
		gamma, beta = self.mlp(pooled).unsqueeze(-1).chunk(2, dim=1)
		return X * (1 + gamma) + beta


class BindTrack(nn.Module):
	"""Protein-conditioned BPNet.

	Parameters
	----------
	protein_dim: int
		Width of the per-residue protein embeddings (1280 for ESM-DBP / ESM2-650M).
	fusion: {"crossattn", "film", "none"}
		"none" ignores the protein. Use it as the protein-agnostic ablation.
	fusion_after: list[int] or None
		Indices of the dilated layers (0-based) to insert a fusion block after.
		Default is the last layer only.
	The other arguments are passed to `bpnetlite.bpnet.BPNet`.
	"""

	def __init__(self, protein_dim, n_filters=64, n_layers=8, n_outputs=2,
		n_control_tracks=2, trimming=None, fusion="crossattn",
		fusion_after=None, d_model=128, n_heads=4, attn_dropout=0.0,
		ffn_mult=2, film_hidden=256, profile_output_bias=True,
		count_output_bias=True):
		super().__init__()
		self.bpnet = BPNet(n_filters=n_filters, n_layers=n_layers,
			n_outputs=n_outputs, n_control_tracks=n_control_tracks,
			trimming=trimming, profile_output_bias=profile_output_bias,
			count_output_bias=count_output_bias, verbose=False)
		self.trimming = self.bpnet.trimming
		self.n_control_tracks = n_control_tracks
		self.fusion = fusion

		if fusion_after is None:
			fusion_after = [n_layers - 1]
		self.fusion_after = sorted(int(i) % n_layers for i in fusion_after)

		self.fusions = nn.ModuleDict()
		if fusion == "none":
			self.fusion_after = []
		for i in self.fusion_after:
			if fusion == "crossattn":
				block = CrossAttentionFusion(n_filters, protein_dim, d_model,
					n_heads, attn_dropout, ffn_mult)
			elif fusion == "film":
				block = FiLMFusion(n_filters, protein_dim, film_hidden)
			else:
				raise ValueError("unknown fusion: {}".format(fusion))
			self.fusions[str(i)] = block

	def forward(self, X, X_ctl=None, P=None, P_mask=None):
		b = self.bpnet
		start, end = b.trimming, X.shape[2] - b.trimming

		# Trunk: identical to BPNet.forward apart from the fusion calls.
		X = b.irelu(b.iconv(X))
		for i in range(b.n_layers):
			X_conv = b.rrelus[i](b.rconvs[i](X))
			X = torch.add(X, X_conv)
			if str(i) in self.fusions:
				X = self.fusions[str(i)](X, P, P_mask)

		# Heads: identical to BPNet.forward.
		if X_ctl is None:
			X_w_ctl = X
		else:
			X_w_ctl = torch.cat([X, X_ctl], dim=1)

		y_profile = b.fconv(X_w_ctl)[:, :, start:end]

		X = torch.mean(X[:, :, max(start-37, 0):end+37], dim=2)
		if X_ctl is not None:
			X_ctl = torch.sum(X_ctl[:, :, max(start-37, 0):end+37], dim=(1, 2))
			X_ctl = X_ctl.unsqueeze(-1)
			X = torch.cat([X, torch.log(X_ctl+1)], dim=-1)

		y_counts = b.linear(X).reshape(X.shape[0], 1)
		return y_profile, y_counts

	def load_bpnet_trunk(self, bpnet_model):
		"""Warm-start the DNA trunk and heads from a trained bpnet-lite BPNet."""
		return self.bpnet.load_state_dict(bpnet_model.state_dict(), strict=False)


class ProteinBank(nn.Module):
	"""Holds the padded per-residue embeddings of every protein, indexed by protein id.

	The buffers are non-persistent, so checkpoints stay small. They are rebuilt
	from the embedding files listed in the run directory.
	"""

	def __init__(self, embeddings, dtype=torch.float16):
		super().__init__()
		lengths = [e.shape[0] for e in embeddings]
		dim = embeddings[0].shape[1]
		emb = torch.zeros(len(embeddings), max(lengths), dim, dtype=dtype)
		mask = torch.zeros(len(embeddings), max(lengths), dtype=torch.bool)
		for i, e in enumerate(embeddings):
			emb[i, :e.shape[0]] = e.to(dtype)
			mask[i, :e.shape[0]] = True
		self.register_buffer("emb", emb, persistent=False)
		self.register_buffer("mask", mask, persistent=False)
		self.dim = dim

	def forward(self, protein_idx):
		return self.emb[protein_idx].float(), self.mask[protein_idx]
