"""Cross-validation folds over TFs for generalization statistics.

    python scripts/make_cv_folds.py metadata/manifest_v2.tsv metadata/cv [--folds 5]

The single v2 split has only 14 held-out TFs from families with no training
member, too few for firm statistics. These folds hold out every TF twice:

  novel   once in the fold that holds out its whole family. Families are
          linked through TFs annotated with more than one family, and linked
          families are held out together, so no training TF shares any family
          with a novel TF.
  seen    once in another fold, alone or with a few relatives, while at least
          one member of its family stays in training. Single-member families
          have no seen fold.

C2H2 zinc fingers are 92 of the 223 TFs. Holding them all out at once would
leave a fold with almost no zinc-finger training data and would make the folds
very uneven, so TFs whose only family is C2H2 ZF get only seen folds.
For them the question is whether the model reads each protein's own finger
array, since every C2H2 protein binds its own motif. "Unknown" family is not
treated as a family: each such TF is its own group.

Writes <out>/fold<k>.tsv (name, split) for `data.split_file`, and
<out>/assignment.tsv (name, tf, family, group, novel_fold, seen_fold).
"""

import argparse
import os

import numpy
import pandas

ZF = "C2H2 ZF"


def families(s):
	return {f.strip() for f in str(s).split(";") if f.strip()} - {"Unknown"}


def main():
	p = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("manifest")
	p.add_argument("out")
	p.add_argument("--folds", type=int, default=5)
	p.add_argument("--seed", type=int, default=0)
	args = p.parse_args()
	K = args.folds
	rng = numpy.random.default_rng(args.seed)

	m = pandas.read_csv(args.manifest, sep="\t")
	fam = {n: families(f) for n, f in zip(m.name, m.family)}

	# Groups: union-find over families. All TFs linked to C2H2 ZF form one
	# group that is never held out as a whole.
	parent = {}

	def find(x):
		while parent.setdefault(x, x) != x:
			parent[x] = parent[parent[x]]
			x = parent[x]
		return x

	for n in m.name:
		# A zinc finger that also has another family is linked through the
		# other family only, so that family can still be held out as novel
		# (the TF itself then counts as seen: it shares C2H2 ZF with training).
		fs = fam[n] - {ZF} or fam[n]
		keys = ["fam:" + f for f in sorted(fs)] or ["tf:" + n]
		for k in keys[1:]:
			parent[find(k)] = find(keys[0])
		parent[find("tf:" + n)] = find(keys[0])
	root = {n: find("tf:" + n) for n in m.name}
	zf_root = find("fam:" + ZF)
	group = {}
	for n in m.name:
		r = root[n]
		members = sorted(x for x in m.name if root[x] == r)
		if r == zf_root:
			group[n] = ZF
		else:
			fs = sorted(set().union(*(fam[x] for x in members)))
			group[n] = "+".join(fs) if fs else "unknown:" + m.tf[m.name == n].iloc[0]

	groups = pandas.Series(group).groupby(pandas.Series(group)).apply(
		lambda s: sorted(s.index)).to_dict()

	# Novel folds: balance TF counts, largest groups first, random tie-break.
	novel = {}
	size = numpy.zeros(K, int)
	order = sorted((g for g in groups if g != ZF),
		key=lambda g: (-len(groups[g]), rng.random()))
	for g in order:
		k = int(numpy.argmin(size + rng.random(K) * 0.1))
		size[k] += len(groups[g])
		for n in groups[g]:
			novel[n] = k

	# Seen folds: each member of a multi-member group once, in a fold other
	# than its group's novel fold, never leaving the group without a training
	# member in that fold.
	seen = {}
	seen_size = numpy.zeros(K, int)
	for g in sorted(groups, key=lambda g: (-len(groups[g]), g)):
		members = list(groups[g])
		if len(members) < 2:
			continue
		rng.shuffle(members)
		held = numpy.zeros(K, int)
		gk = novel.get(members[0])
		for n in members:
			ok = [k for k in range(K) if k != gk and held[k] < len(members) - 1]
			k = min(ok, key=lambda k: (seen_size[k] + size[k], held[k], rng.random()))
			seen[n] = k
			held[k] += 1
			seen_size[k] += 1

	os.makedirs(args.out, exist_ok=True)
	a = pandas.DataFrame({"name": m.name, "tf": m.tf, "family": m.family,
		"group": m.name.map(group), "novel_fold": m.name.map(novel).astype("Int64"),
		"seen_fold": m.name.map(seen).astype("Int64")})
	a.to_csv(os.path.join(args.out, "assignment.tsv"), sep="\t", index=False)
	for k in range(K):
		held = (a.novel_fold == k) | (a.seen_fold == k)
		pandas.DataFrame({"name": a.name, "split": numpy.where(held.fillna(False),
			"heldout", "train")}).to_csv(os.path.join(args.out,
			"fold{}.tsv".format(k)), sep="\t", index=False)
		print("fold {}: train {} | held out: novel {} seen {}".format(k,
			int((~held.fillna(False)).sum()), int((a.novel_fold == k).sum()),
			int((a.seen_fold == k).sum())))
	print("groups: {} ({} TFs in the {} group, seen folds only)".format(
		len(groups), len(groups[ZF]), ZF))
	print("TFs with a novel fold: {}, with a seen fold: {}".format(
		int(a.novel_fold.notna().sum()), int(a.seen_fold.notna().sum())))


if __name__ == "__main__":
	main()
