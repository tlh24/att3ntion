"""Validation loss for the three arms the experiment was designed around."""
import argparse, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = [("hg", "hypergraph  (3 gathers)", "#D55E00"),
        ("hg1g", "hypergraph  (1 gather)", "#E69F00"),
        ("std_1L", "standard attention  (1 layer)", "#009E73")]

ap = argparse.ArgumentParser()
ap.add_argument("--losslog-dir", type=Path, default=Path(__file__).parent / "runs" / "inhouse")
ap.add_argument("--out", type=Path, default=Path(__file__).parent / "runs" / "val_loss.png")
ap.add_argument("--log-name", type=str, default="m3")
ap.add_argument("--title", type=str, default="Match3: validation loss, mean of 8 seeds")
a = ap.parse_args()

fig, ax = plt.subplots(figsize=(7.5, 4.6))
for tag, label, colour in ARMS:
    cs = [np.genfromtxt(f, delimiter=",", names=True, invalid_raise=False)
          for f in sorted(glob.glob(str(a.losslog_dir / f"metrics_{tag}_t8_{a.log_name}_r*.csv")))]
    n = min(len(c) for c in cs)
    loss = np.vstack([c["val_loss"][:n] for c in cs])
    step, mean = cs[0]["step"][:n], loss.mean(axis=0)
    ci = 1.96 * loss.std(axis=0, ddof=1) / np.sqrt(len(cs))
    ax.plot(step, mean, color=colour, lw=2, label=f"{label}   n={len(cs)}")
    ax.fill_between(step, mean - ci, mean + ci, color=colour, alpha=0.18, lw=0)

ax.set_xlabel("training step")
ax.set_ylabel("validation loss  (BCE per token)")
ax.set_title(a.title, color="#1a1a1a")
ax.grid(True, color="#d8d8d4", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(colors="#5c5c5c")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(a.out, dpi=150)
print(f"wrote {a.out}")
