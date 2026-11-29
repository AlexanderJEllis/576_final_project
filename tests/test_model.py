import pytest
import torch
from bpnetlite.bpnet import BPNet

from bindtrack.model import BindTrack, ProteinBank

torch.manual_seed(0)
L, E = 2114, 24


def inputs(B=3, T=17, n_ctl=2):
	X = torch.nn.functional.one_hot(torch.randint(4, (B, L)), 4).permute(0, 2, 1).float()
	X_ctl = torch.rand(B, n_ctl, L) if n_ctl else None
	P = torch.randn(B, T, E)
	mask = torch.ones(B, T, dtype=torch.bool)
	mask[0, 10:] = False
	return X, X_ctl, P, mask


def reference(model, X, X_ctl):
	ref = BPNet(n_filters=16, n_layers=4, n_control_tracks=model.n_control_tracks,
		trimming=model.trimming, verbose=False)
	ref.load_state_dict(model.bpnet.state_dict())
	return ref.eval()(X, X_ctl)


@pytest.mark.parametrize("fusion", ["none", "crossattn", "film"])
@pytest.mark.parametrize("n_ctl", [0, 2])
def test_matches_bpnet_at_init(fusion, n_ctl):
	"""The copied trunk and heads equal bpnet-lite's BPNet.forward; the fusion
	blocks start as the identity."""
	m = BindTrack(E, n_filters=16, n_layers=4, n_control_tracks=n_ctl,
		trimming=557, fusion=fusion, d_model=16, n_heads=2).eval()
	X, X_ctl, P, mask = inputs(n_ctl=n_ctl)
	with torch.no_grad():
		yp, yc = m(X, X_ctl, P, mask)
		rp, rc = reference(m, X, X_ctl)
	assert yp.shape == (3, 2, 1000) and yc.shape == (3, 1)
	torch.testing.assert_close(yp, rp)
	torch.testing.assert_close(yc, rc)


def open_gates(m):
	with torch.no_grad():
		for f in m.fusions.values():
			for name, p in f.named_parameters():
				if "gate" in name:
					p.fill_(1.0)
				elif name.startswith("mlp.3"):
					p.normal_(0, 0.1)


@pytest.mark.parametrize("fusion", ["crossattn", "film"])
def test_protein_changes_output_and_padding_does_not(fusion):
	m = BindTrack(E, n_filters=16, n_layers=4, fusion=fusion, d_model=16,
		n_heads=2, fusion_after=[1, 3]).eval()
	open_gates(m)
	X, X_ctl, P, mask = inputs()
	with torch.no_grad():
		base = m(X, X_ctl, P, mask)[0]
		other = m(X, X_ctl, torch.randn_like(P), mask)[0]
		P2 = P.clone()
		P2[0, 10:] = 1e3  # padded positions of example 0
		padded = m(X, X_ctl, P2, mask)[0]
	assert not torch.allclose(base, other)
	torch.testing.assert_close(base[0], padded[0])


def test_gates_receive_gradient():
	m = BindTrack(E, n_filters=16, n_layers=4, d_model=16, n_heads=2)
	X, X_ctl, P, mask = inputs()
	yp, yc = m(X, X_ctl, P, mask)
	(yp.square().mean() + yc.square().mean()).backward()
	assert m.fusions["3"].attn_gate.grad.abs().item() > 0


def test_attention_weights_match_sdpa():
	m = BindTrack(E, n_filters=16, n_layers=4, d_model=16, n_heads=2).eval()
	open_gates(m)
	block = m.fusions["3"]
	h = torch.randn(2, 16, 50)
	_, _, P, mask = inputs(B=2)
	with torch.no_grad():
		a = block(h, P, mask)
		b, w = block(h, P, mask, return_attention=True)
	torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
	assert w[0, :, :, 10:].abs().max() == 0


def test_protein_bank():
	bank = ProteinBank([torch.randn(5, E), torch.randn(9, E)], dtype=torch.float32)
	P, mask = bank(torch.tensor([1, 0, 1]))
	assert P.shape == (3, 9, E)
	assert mask.sum(1).tolist() == [9, 5, 9]
