"""Aggregate the in-house Match3 sweep (task 8 of the compositional harness).

Arms are run on paired seeds (`1000*task + replicate`), so within a replicate
every arm sees identical data and initialisation. That makes the per-seed
differences meaningful on their own, and they are reported here as such -- the
task-3 pilot's lesson was that unpaired means with wide CIs can hide or invent
an effect at this sample size.

The headline contrast is hg vs hg1g. Read it with two caveats that the numbers
alone do not show:
  * hg spends twice the attention FLOPs; the arms are param-matched, not
    compute-matched.
  * hg1g keeps every projection but strands Wv_q, which feeds only Yr/Ys and
    gets no gradient once they are gone. Its *active* parameter count is lower
    than its reported one by d_model^2 per layer, and that is printed below.
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = [
    ("hg",            "hypergraph  Yq+Yr+Ys",      "#D55E00", "-"),
    ("hg1g",          "hypergraph  Yq only",       "#E69F00", "--"),
    ("tens3_pmatch",  "3x independent Yq (param)", "#A24BC4", "-"),
    ("tensor",        "tensor (single Yq)",        "#CC79A7", ":"),
    ("strassen",      "Strassen",                  "#0072B2", "-"),
    ("std_1L",        "standard  1 layer",         "#009E73", ":"),
    ("std_2L",        "standard  2 layers",        "#009E73", "--"),
    ("std_2L_pm102",  "standard  2L, param-match",  "#66A61E", "--"),
    ("std_2L_pm104",  "standard  2L, param-match+", "#66A61E", ":"),
    ("std_6L",        "standard  6 layers",        "#009E73", "-"),
]
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#d8d8d4"


def ci95(v):
    v = np.asarray(v, float)
    return 0.0 if v.size < 2 else 1.96 * v.std(ddof=1) / np.sqrt(v.size)


def load(losslog_dir, tag, task, log_name):
    runs = {}
    for sf in sorted(glob.glob(str(losslog_dir / f"summary_{tag}_t{task}_{log_name}_r*.json"))):
        r = int(re.search(r"_r(\d+)\.json$", sf).group(1))
        d = json.loads(Path(sf).read_text())
        mf = losslog_dir / f"metrics_{tag}_t{task}_{log_name}_r{r}.csv"
        # invalid_raise=False: a run still in flight has a half-written final
        # line, and refusing to plot the other 63 runs over that is silly
        d["_curve"] = (np.atleast_1d(np.genfromtxt(mf, delimiter=",", names=True,
                                                   invalid_raise=False))
                       if mf.exists() else None)
        runs[r] = d
    return runs


def fmt(v, pct=True):
    v = [x for x in v if x is not None]
    if not v:
        return "--"
    a = np.asarray(v, float)
    u = "%" if pct else ""
    return f"{np.median(a):.2f}{u} / {a.mean():.2f}±{ci95(a):.2f} [{a.min():.1f}, {a.max():.1f}]"


def sign_test(diffs):
    """Two-sided exact sign test -- no normality assumption, tiny n."""
    from math import comb
    n = sum(1 for d in diffs if d != 0)
    k = sum(1 for d in diffs if d > 0)
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--losslog-dir", type=Path,
                    default=Path(__file__).resolve().parents[1] / "compositional" / "losslogs")
    ap.add_argument("--task", type=int, default=8)
    ap.add_argument("--log-name", type=str, default="m3")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", type=str, default="Match3 in the in-house compositional harness (task 8)")
    args = ap.parse_args()
    out = args.out or Path(__file__).resolve().parent / "runs" / "inhouse.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    data = {tag: load(args.losslog_dir, tag, args.task, args.log_name)
            for tag, *_ in ARMS}
    data = {k: v for k, v in data.items() if v}
    if not data:
        raise SystemExit(f"no runs under {args.losslog_dir}")

    print(f"\n{'arm':28s} {'n':>2s} {'params':>8s} {'active':>8s} {'attnGF':>7s}  final val acc")
    print("-" * 108)
    for tag, label, _, _ in ARMS:
        if tag not in data:
            continue
        runs = data[tag]
        any_d = next(iter(runs.values()))
        # hg1g keeps Wv_q as dead weight: it feeds only the Yr/Ys branches
        dead = any_d["hidden_dim"] ** 2 * any_d["n_layers"] if tag == "hg1g" else 0
        print(f"{label:28s} {len(runs):2d} {any_d['total_params']:8d} "
              f"{any_d['total_params'] - dead:8d} "
              f"{any_d['attn_flops_per_batch'] / 1e9:7.2f}  "
              f"{fmt([d['final_val_acc'] for d in runs.values()])}")

    # uncontended ms/step, measured one arm at a time by timing_pass.sh --
    # the sweep's own train_seconds are inflated by 8-way contention
    timing = {}
    for f in glob.glob(str(args.losslog_dir / f"summary_*_t{args.task}_timing_r1.json")):
        d = json.loads(Path(f).read_text())
        steps = d["epochs"] * (45000 // d["batch_size"])
        timing[d["tag"]] = d["train_seconds"] / steps * 1000.0

    if timing:
        print("\nuncontended wall-clock (one arm alone on one GPU)")
        print(f"  {'arm':28s} {'ms/step':>8s} {'steps->90%':>11s} {'sec->90%':>9s}")
        for tag, label, _, _ in ARMS:
            if tag not in data or tag not in timing:
                continue
            st = [d.get("steps_to_90") for d in data[tag].values() if d.get("steps_to_90")]
            med = np.median(st) if st else None
            sec = f"{med * timing[tag] / 1000.0:9.1f}" if med else "       --"
            stx = f"{med:11.0f}" if med else "         --"
            print(f"  {label:28s} {timing[tag]:8.2f} {stx} {sec}")

    print("\nsteps to threshold (median / mean±CI [min, max]); '--' = never reached")
    for tag, label, _, _ in ARMS:
        if tag not in data:
            continue
        runs = data[tag]
        cells = []
        for th in (90.0, 95.0):
            v = [d.get(f"steps_to_{int(th)}") for d in runs.values()]
            cells.append(f"{th:.0f}%: {fmt(v, pct=False)}")
        print(f"  {label:28s} " + "   ".join(cells))

    print("\npaired contrasts (same seed, same data and init)")
    for a, b in [("hg", "hg1g"), ("hg", "tens3_pmatch"), ("hg", "std_2L_pm102"),
                 ("hg", "std_6L"), ("tens3_pmatch", "hg1g")]:
        if a not in data or b not in data:
            continue
        common = sorted(set(data[a]) & set(data[b]))
        if not common:
            continue
        diffs = [data[a][r]["final_val_acc"] - data[b][r]["final_val_acc"] for r in common]
        wins = sum(1 for d in diffs if d > 0)
        print(f"  {a:14s} - {b:14s}  n={len(common)}  mean {np.mean(diffs):+.2f} pts "
              f"±{ci95(diffs):.2f}   {wins}/{len(common)} seeds favour {a}   "
              f"sign test p={sign_test(diffs):.4f}")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for tag, label, colour, ls in ARMS:
        if tag not in data:
            continue
        curves = [d["_curve"] for d in data[tag].values() if d["_curve"] is not None]
        if not curves:
            continue
        n = min(len(c) for c in curves)
        acc = np.vstack([c["val_acc"][:n] for c in curves])
        step = curves[0]["step"][:n]
        m = acc.mean(axis=0)
        e = np.array([ci95(acc[:, i]) for i in range(n)])
        axs[0].plot(step, np.median(acc, axis=0), color=colour, ls=ls, lw=1.8, label=label)
        axs[1].plot(step, m, color=colour, ls=ls, lw=1.8, label=label)
        axs[1].fill_between(step, m - e, m + e, color=colour, alpha=0.15, lw=0)

    for ax, title in zip(axs, ["median across seeds", "mean with 95% CI"]):
        ax.set_xlabel("training step"); ax.set_ylabel("validation accuracy (%)")
        ax.set_title(title, color=INK); ax.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(colors=MUTED)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(args.title, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
