"""Match3 data generation, following the Strassen Attention paper's protocol.

y_i = 1 iff there exist j, k with (x_i + x_j + x_k) = 0 (mod M). j and k range
over all positions including i itself, so a token can match against itself.

Sequences come from the paper's own generator (`vendor/dataset.py`, unedited).
That generator builds sequences adversarially -- at each step it picks the next
value from the set that does *not* complete a triple, so the positive rate stays
near 50% instead of saturating at 1.0, which is what a uniform draw would give
at these lengths. Its labels are recomputed here with an independent O(n^2)
checker; the two must agree exactly or the cache is not written.

Splits follow cmds/empirical/match3/hyperparams.json entry "33":
  train_val  50000 sequences, length 30-35, 4 bins, split 90/10
  test        5000 sequences, length 29      (shorter than training)
  test_above  5000 sequences, length 36      (longer than training)

The paper's generator draws only 5000 sequences from scratch and fills the rest
by permuting them, so the random 90/10 split leaves 98% of `val` as permutations
of training sequences (a multiset lookup table scores 98.6% on it). `val_clean`
is the in-distribution split the paper should have had: length 30-35, generated
from scratch under a different seed, with any multiset that also occurs in
`train` removed.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor.dataset import Match3Dataset

M_NUMBER = 37
PAD_LABEL = -100

SPLITS = {
    "train_val": dict(num_instances=50000, min_len=30, seq_len=35, num_bins=4),
    "test":      dict(num_instances=5000,  min_len=29, seq_len=29, num_bins=4),
    "test_above":dict(num_instances=5000,  min_len=36, seq_len=36, num_bins=4),
    "val_clean": dict(num_instances=5000,  min_len=30, seq_len=35, num_bins=4),
}
FRAC_TRAIN = 0.9


def match3_targets(seq, M=M_NUMBER):
    """Independent O(n^2) reimplementation of the generator's O(n^3) label loop.

    y_i = 1 iff -x_i mod M is reachable as (x_j + x_k) mod M for some j, k.
    """
    r = np.asarray(seq, dtype=np.int64) % M
    reachable = np.zeros(M, dtype=bool)
    reachable[((r[:, None] + r[None, :]) % M).ravel()] = True
    return reachable[(-r) % M].astype(np.int8)


def build_split(name, seed, M=M_NUMBER, verbose=True):
    cfg = SPLITS[name]
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    ds = Match3Dataset(M=M, **cfg)
    if verbose:
        print(f"  [{name}] {len(ds)} sequences in {time.time() - t0:.0f}s")

    n = len(ds)
    max_len = max(len(s) for s in ds.data)
    seqs = np.zeros((n, max_len), dtype=np.int16)
    labels = np.full((n, max_len), PAD_LABEL, dtype=np.int8)
    lens = np.zeros(n, dtype=np.int16)

    for i, (s, y) in enumerate(zip(ds.data, ds.labels)):
        s = np.asarray(s, dtype=np.int64)
        L = len(s)
        want = match3_targets(s, M)
        got = np.asarray(y, dtype=np.int8)
        if not np.array_equal(want, got):
            raise AssertionError(
                f"{name}[{i}]: vendored labels disagree with the O(n^2) checker "
                f"({int((want != got).sum())} of {L} positions)"
            )
        seqs[i, :L] = s
        labels[i, :L] = want
        lens[i] = L

    return seqs, labels, lens


def describe(name, seqs, labels, lens):
    valid = labels != PAD_LABEL
    per_seq = np.array([labels[i, :lens[i]].mean() for i in range(len(lens))])
    print(
        f"  [{name}] n={len(lens)} len={lens.min()}-{lens.max()} "
        f"values={seqs[valid].min()}-{seqs[valid].max()} "
        f"token_pos_rate={labels[valid].mean():.4f} "
        f"seq_pos_rate mean={per_seq.mean():.4f} median={np.median(per_seq):.4f} "
        f"[{per_seq.min():.3f}, {per_seq.max():.3f}]"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=45, help="paper MASTER_SEED is 45")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--splits", type=str, default="train_val,test,test_above,val_clean")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.splits.split(","):
        seqs, labels, lens = build_split(name, seed=args.seed + (name == "val_clean"))
        if name == "val_clean":
            z = np.load(args.out / f"match3_train_seed{args.seed}.npz")
            seen = {tuple(sorted(s[:l].tolist())) for s, l in zip(z["seqs"], z["lens"])}
            keep = np.array([tuple(sorted(s[:l].tolist())) not in seen
                             for s, l in zip(seqs, lens)])
            print(f"  [val_clean] dropped {int((~keep).sum())} sequences whose multiset is in train")
            seqs, labels, lens = seqs[keep], labels[keep], lens[keep]
        describe(name, seqs, labels, lens)

        if name == "train_val":
            rng = np.random.default_rng(args.seed)
            perm = rng.permutation(len(lens))
            cut = int(len(lens) * FRAC_TRAIN)
            for part, idx in (("train", perm[:cut]), ("val", perm[cut:])):
                path = args.out / f"match3_{part}_seed{args.seed}.npz"
                np.savez_compressed(path, seqs=seqs[idx], labels=labels[idx],
                                    lens=lens[idx], M=M_NUMBER)
                describe(part, seqs[idx], labels[idx], lens[idx])
                print(f"  wrote {path}")
        else:
            path = args.out / f"match3_{name}_seed{args.seed}.npz"
            np.savez_compressed(path, seqs=seqs, labels=labels, lens=lens, M=M_NUMBER)
            print(f"  wrote {path}")


if __name__ == "__main__":
    main()
