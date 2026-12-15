"""Aggregate the Match3 parity runs and draw the comparison figure.

Reports the paper's own headline metric (median accuracy across seeds, per
epoch) alongside mean with a 95% CI, because the median alone hides how much
of the spread is seed noise -- the lesson from the task-3 role-conditioning
pilot, where n=5 gave CIs wide enough to swallow the effect being claimed.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

#: tag -> (label, colour, linestyle). Colours are the pilot's palette.
ARMS = [
    ("smarter",            "Strassen (paper)",        "#0072B2", "-"),
    ("third_order",        "third-order (paper)",     "#56B4E9", "-"),
    ("standard",           "standard (paper)",        "#009E73", "-"),
    ("att3_hypergraph",    "hypergraph  Yq+Yr+Ys",    "#D55E00", "-"),
    ("att3_hypergraph_1g", "hypergraph  Yq only",     "#E69F00", "--"),
    ("att3_tensor",        "tensor (att3ntion)",      "#A24BC4", ":"),
    ("att3_strassen",      "Strassen (att3ntion)",    "#CC79A7", ":"),
    ("att3_standard",      "standard (att3ntion)",    "#66A61E", "--"),
]
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#d8d8d4"


def ci95(a, axis=0):
    n = a.shape[axis]
    if n < 2:
        return np.zeros(a.shape[1 - axis] if a.ndim > 1 else 1)
    return 1.96 * a.std(axis=axis, ddof=1) / np.sqrt(n)


def load(run_dir, tag):
    runs = []
    for jf in sorted(glob.glob(str(run_dir / f"{tag}_s*.json"))):
        summary = json.loads(Path(jf).read_text())
        cf = Path(jf).with_suffix(".csv")
        curve = np.genfromtxt(cf, delimiter=",", names=True) if cf.exists() else None
        runs.append((summary, np.atleast_1d(curve) if curve is not None else None))
    return runs


def fmt_pct(vals):
    v = np.asarray([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if v.size == 0:
        return "--"
    return (f"{np.median(v):.2f} / {v.mean():.2f}±{ci95(v[:, None])[0]:.2f} "
            f"[{v.min():.2f}, {v.max():.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=HERE / "runs" / "parity")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.run_dir / "parity.png"

    present = [(tag, label, c, ls) for tag, label, c, ls in ARMS
               if load(args.run_dir, tag)]
    if not present:
        raise SystemExit(f"no runs found under {args.run_dir}")

    print(f"\n{'arm':26s} {'n':>2s} {'params':>8s} {'paperMax':>9s} "
          f"{'final val acc  median / mean±CI [min, max]':>44s}")
    print("-" * 114)
    rows = []
    for tag, label, colour, ls in present:
        runs = load(args.run_dir, tag)
        finals = [s["final_val_acc"] for s, _ in runs]
        bests = [s["best_val_acc"] for s, _ in runs]
        tests = [s.get("final_test_acc") for s, _ in runs]
        above = [s.get("final_test_above_acc") for s, _ in runs]
        secs = [s["train_seconds"] for s, _ in runs]
        # the paper's own headline (plots/main_figure.py): the maximum over
        # epochs of the median-across-seeds curve, not the final epoch
        curves = [c for _, c in runs if c is not None]
        k = min(len(c) for c in curves)
        paper_max = np.median(np.vstack([c["val_acc"][:k] for c in curves]), axis=0).max()
        print(f"{label:26s} {len(runs):2d} {runs[0][0]['params']:8d} {paper_max:9.2f} "
              f"{fmt_pct(finals):>44s}")
        rows.append(dict(tag=tag, label=label, n=len(runs), paper_metric=float(paper_max),
                         params=runs[0][0]["params"],
                         attn_params=runs[0][0]["attn_params"],
                         final_val=fmt_pct(finals), best_val=fmt_pct(bests),
                         test=fmt_pct([t for t in tests if t != ""]),
                         test_above=fmt_pct([t for t in above if t != ""]),
                         median_train_seconds=float(np.median(secs))))
    print("-" * 104)
    print("len-29 test / len-36 test:")
    for r in rows:
        print(f"  {r['label']:26s} {r['test']:>44s}   {r['test_above']:>44s}")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for tag, label, colour, ls in present:
        runs = load(args.run_dir, tag)
        curves = [c for _, c in runs if c is not None]
        if not curves:
            continue
        n = min(len(c) for c in curves)
        acc = np.vstack([c["val_acc"][:n] for c in curves])
        ep = np.arange(n)
        axs[0].plot(ep, np.median(acc, axis=0), color=colour, ls=ls, lw=1.8, label=label)
        m, e = acc.mean(axis=0), ci95(acc)
        axs[1].plot(ep, m, color=colour, ls=ls, lw=1.8, label=label)
        axs[1].fill_between(ep, m - e, m + e, color=colour, alpha=0.15, lw=0)

    for ax, title in zip(axs, ["median across seeds (paper's metric)",
                               "mean with 95% CI"]):
        ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy (%)")
        ax.set_title(title, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Match3 in the Strassen Attention harness", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")
    (args.run_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {args.run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
