"""Match3 as a task for the in-house compositional harness.

The parity harness (parity/train.py) runs Match3 inside the paper's model
stack. This module instead feeds the same cached sequences to
experiments/compositional/train.py, whose invariants -- RMSNorm, a 3*d ReLU
FFN, AdamW amsgrad, grad clip 1.0, paired seeds, fp32 -- are held fixed across
every attention mechanism we compare. Same task, two harnesses: agreement
between them is the evidence that a result is about the mechanism rather than
about one codebase's conventions.

Token features mirror the paper's `theoretical` embedding so the arms are not
separated by how the input is presented, with one addition: channel 0 carries
an occupancy flag, because the compositional trainer passes only (x, y) tensors
and the model has to recover the padding mask from x itself.

  x[..., 0] = 1 for a real token, 0 for padding   (drives the attention mask)
  x[..., 1] = position / M^2
  x[..., 2] = value / M^2
  x[..., 3] = value^2 / M^2
  x[..., 4] = 1
  y[..., 0] = occupancy, y[..., 1] = the Match3 label

`embed` selects the input presentation: "theoretical" is the paper's scaling
above (/M^2); "scaled" divides by M instead, so values span [0, 1] rather than
[0, 0.03]; "raw" drops the features and puts the integer value itself in
x[..., 1] (0 for padding) so the model has to learn its own embedding.
"""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
M_NUMBER = 37
PAD_LABEL = -100
INPUT_DIM = 5
OCCUPANCY_CHANNEL = 0
LABEL_CHANNEL = 1

_cache = {}


def _load(split, seed):
    key = (split, seed)
    if key not in _cache:
        path = DATA_DIR / f"match3_{split}_seed{seed}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing -- run experiments/match3/gen_data.py first"
            )
        z = np.load(path)
        _cache[key] = (z["seqs"], z["labels"], z["lens"])
    return _cache[key]


def encode(seqs, labels, lens, ntok=None, embed="theoretical"):
    n, width = seqs.shape
    ntok = width if ntok is None else ntok
    occupied = (np.arange(ntok)[None, :] < lens[:, None]).astype(np.float32)
    value = seqs[:, :ntok].astype(np.float32) * occupied
    position = np.broadcast_to(np.arange(ntok, dtype=np.float32), (n, ntok))
    scale = float(M_NUMBER if embed == "scaled" else M_NUMBER ** 2)

    if embed == "raw":
        x = np.stack([occupied, value], axis=-1)
    else:
        x = np.stack([
            occupied,
            position / scale,
            value / scale,
            (value ** 2) / scale,
            np.ones_like(value),
        ], axis=-1)

    y = np.zeros_like(x)
    y[..., OCCUPANCY_CHANNEL] = occupied
    y[..., LABEL_CHANNEL] = np.where(labels[:, :ntok] == PAD_LABEL, 0,
                                     labels[:, :ntok]).astype(np.float32) * occupied
    return x, y


def genData8(nsamples, do_print=False, validation=False, seed=45, embed="theoretical"):
    """Signature matches genData3/4/7 in gen_data_comp.py.

    The split is a fixed cache, so `nsamples` truncates rather than generates;
    asking for more than the split holds returns the whole split.
    """
    split = "val" if validation else "train"
    seqs, labels, lens = _load(split, seed)
    take = min(int(nsamples), len(lens)) if nsamples else len(lens)
    x, y = encode(seqs[:take], labels[:take], lens[:take], embed=embed)
    if do_print:
        valid = y[..., OCCUPANCY_CHANNEL] > 0.5
        print(f"match3 {split}: n={take} ntok={x.shape[1]} "
              f"positive_rate={y[..., LABEL_CHANNEL][valid].mean():.4f}")
    return x, y


def genData8Split(split, seed=45, embed="theoretical"):
    """A whole held-out split (test = length 29, test_above = length 36).

    These are generated from scratch, unlike val, 98% of which is permutations
    of training sequences.
    """
    return encode(*_load(split, seed), embed=embed)
