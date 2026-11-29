"""The reference genome as memory-mapped uint8 codes (A=0, C=1, G=2, T=3, other=4).

One copy of the genome (about 3 GB for hg38) serves every TF. Each example's
one-hot window is built on the fly instead of storing a copy per TF and locus.
"""

import os

import numpy
import pyfaidx

_LUT = numpy.full(256, 4, dtype=numpy.uint8)
for _i, _c in enumerate("ACGT"):
	_LUT[ord(_c)] = _i
	_LUT[ord(_c.lower())] = _i

# Code 4 (N or other) becomes an all-zero column, as in tangermeme (ignore=['N']).
_ONE_HOT = numpy.zeros((5, 4), dtype=numpy.float32)
_ONE_HOT[numpy.arange(4), numpy.arange(4)] = 1


def fasta_to_codes(fasta, out_dir, chroms=None):
	"""Write one `<chrom>.npy` of uint8 codes per chromosome."""
	os.makedirs(out_dir, exist_ok=True)
	fa = pyfaidx.Fasta(fasta, as_raw=True, sequence_always_upper=False)
	for name in fa.keys():
		if chroms is not None and name not in chroms:
			continue
		seq = numpy.frombuffer(fa[name][:].encode("ascii"), dtype=numpy.uint8)
		numpy.save(os.path.join(out_dir, "{}.npy".format(name)), _LUT[seq])
	fa.close()


class Genome:
	def __init__(self, genome_dir):
		self.genome_dir = genome_dir
		self.chroms = {}
		for f in sorted(os.listdir(genome_dir)):
			if f.endswith(".npy"):
				self.chroms[f[:-4]] = None

	def _get(self, chrom):
		arr = self.chroms[chrom]
		if arr is None:
			arr = numpy.load(os.path.join(self.genome_dir, chrom + ".npy"),
				mmap_mode="r")
			self.chroms[chrom] = arr
		return arr

	def __getstate__(self):
		# Memory maps are reopened in each DataLoader worker.
		return {"genome_dir": self.genome_dir,
			"chroms": dict.fromkeys(self.chroms)}

	def codes(self, chrom, start, end):
		arr = self._get(chrom)
		out = numpy.full(end - start, 4, dtype=numpy.uint8)
		s, e = max(start, 0), min(end, len(arr))
		if e > s:
			out[s - start:e - start] = arr[s:e]
		return out

	def one_hot(self, chrom, start, end):
		"""(4, end - start) float32 one-hot; positions outside the chromosome are zeros."""
		return _ONE_HOT[self.codes(chrom, start, end)].T.copy()
