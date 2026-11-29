"""Per-residue protein embeddings with ESM-DBP (or plain ESM2).

    python -m bindtrack.embed --fasta proteins.fa --out-dir data/embeddings \
        --checkpoint data/esm_dbp/ESM-DBP.model

Writes one <id>.pt per FASTA record. Each holds a float16 (length, 1280) tensor
taken from the final layer (33), with BOS/EOS removed. The id is the first word
of the header, with "sp|P12345|NAME_HUMAN" headers reduced to P12345.

ESM-DBP (Zeng et al., Nat Commun 2024; huggingface.co/zengwenwu/ESM-DBP) is a
domain-adapted ESM2-650M. Its own prediction.py builds `esm.ESM2()` with default
arguments, wraps it in DataParallel and loads ESM-DBP.model as a state dict. This
script does the same, stripping the "module." prefix. With no --checkpoint it uses
the public esm2_t33_650M_UR50D weights, which is also a useful ablation.

ESM2 takes at most 1022 residues. Longer proteins are embedded in overlapping
windows, and positions covered by more than one window are averaged.
"""

import argparse
import os

import torch

MAX_RES = 1022


def load_model(checkpoint, model_name):
	import esm
	if checkpoint:
		model = esm.ESM2()
		alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
		state = torch.load(checkpoint, map_location="cpu")
		if not isinstance(state, dict):
			state = state.state_dict()
		state = {k.removeprefix("module."): v for k, v in state.items()}
		model.load_state_dict(state)
	else:
		model, alphabet = getattr(esm.pretrained, model_name)()
	return model.eval(), alphabet


def read_fasta(path):
	records, name, seq = [], None, []
	with open(path) as f:
		for line in f:
			line = line.strip()
			if line.startswith(">"):
				if name is not None:
					records.append((name, "".join(seq)))
				name = line[1:].split()[0]
				parts = name.split("|")
				if len(parts) >= 3 and parts[0] in ("sp", "tr"):
					name = parts[1]
				seq = []
			elif line:
				seq.append(line)
	if name is not None:
		records.append((name, "".join(seq)))
	return records


@torch.no_grad()
def embed_sequence(model, alphabet, seq, device, window=MAX_RES, stride=511):
	converter = alphabet.get_batch_converter()
	layer = model.num_layers
	starts = [0] if len(seq) <= window else \
		list(range(0, len(seq) - window, stride)) + [len(seq) - window]
	total, count = None, torch.zeros(len(seq), 1)
	for s in starts:
		_, _, tokens = converter([("x", seq[s:s+window])])
		rep = model(tokens.to(device), repr_layers=[layer])["representations"][layer]
		rep = rep[0, 1:-1].float().cpu()
		if total is None:
			total = torch.zeros(len(seq), rep.shape[1])
		total[s:s+rep.shape[0]] += rep
		count[s:s+rep.shape[0]] += 1
	return total / count


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--fasta", required=True)
	p.add_argument("--out-dir", required=True)
	p.add_argument("--checkpoint", default=None, help="ESM-DBP.model state dict")
	p.add_argument("--model-name", default="esm2_t33_650M_UR50D",
		help="fair-esm pretrained model used when no --checkpoint is given")
	p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	p.add_argument("--overwrite", action="store_true")
	args = p.parse_args()

	torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
	os.makedirs(args.out_dir, exist_ok=True)
	model, alphabet = load_model(args.checkpoint, args.model_name)
	model = model.to(args.device)

	for name, seq in read_fasta(args.fasta):
		out = os.path.join(args.out_dir, "{}.pt".format(name))
		if os.path.exists(out) and not args.overwrite:
			continue
		emb = embed_sequence(model, alphabet, seq.upper(), args.device)
		torch.save(emb.half(), out)
		print(name, tuple(emb.shape), flush=True)


if __name__ == "__main__":
	main()
