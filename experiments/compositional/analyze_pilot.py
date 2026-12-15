import argparse, glob, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

LOSSLOG_DIR = Path(__file__).resolve().parent / "losslogs"

ARMS = [
	("a2_sym",    "2  symmetric  Yq+Yr+Ys",   "#0072B2", "-"),
	("a1_yq",     "1  single  Yq",            "#D55E00", "-"),
	("a3_pmatch", "3a ensemble x3 param-match","#A24BC4", "-"),
	("a3_fmatch", "3b ensemble x3 flop-match", "#A24BC4", "--"),
	("a4_std",    "4  standard attention",    "#009E73", "-"),
]
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#d8d8d4"


def clean_timings(task, log_name="timing"):
	"""s/step measured serially, one run alone on the GPU — the sweep's own
	train_seconds are inflated by 10-way contention."""
	out = {}
	for f in glob.glob(str(LOSSLOG_DIR / f"summary_*_t{task}_{log_name}_r1.json")):
		d = json.loads(Path(f).read_text())
		steps = d["epochs"] * 1500
		out[d["tag"]] = d["train_seconds"] / steps
	return out


CLEAN_SEC_PER_STEP = {}


def load(tag, task, log_name):
	runs = []
	for mf in sorted(glob.glob(str(LOSSLOG_DIR / f"metrics_{tag}_t{task}_{log_name}_r*.csv"))):
		r = int(re.search(r"_r(\d+)\.csv$", mf).group(1))
		sf = LOSSLOG_DIR / f"summary_{tag}_t{task}_{log_name}_r{r}.json"
		if not sf.exists():
			continue
		d = np.genfromtxt(mf, delimiter=",", names=True)
		runs.append((r, np.atleast_1d(d), json.loads(sf.read_text())))
	return runs


def stack(runs, field):
	n = min(len(d) for _, d, _ in runs)
	return np.vstack([d[field][:n] for _, d, _ in runs])


def ci95(a, axis=0):
	n = a.shape[axis]
	if n < 2:
		return np.zeros(a.shape[1 - axis])
	return 1.96 * a.std(axis=axis, ddof=1) / np.sqrt(n)


def fmt(vals, pct=False):
	v = [x for x in vals if x is not None]
	if not v:
		return "never"
	v = np.array(v, dtype=float)
	u = "%" if pct else ""
	s = f"{v.mean():.2f}{u}" if pct else f"{v.mean():.0f}"
	med = f"{np.median(v):.2f}{u}" if pct else f"{np.median(v):.0f}"
	lo = f"{v.min():.2f}{u}" if pct else f"{v.min():.0f}"
	hi = f"{v.max():.2f}{u}" if pct else f"{v.max():.0f}"
	c = ci95(v.reshape(-1, 1))[0] if len(v) > 1 else 0.0
	c = f"{c:.2f}" if pct else f"{c:.0f}"
	miss = len(vals) - len(v)
	tail = f"  ({miss}/{len(vals)} never reached)" if miss else ""
	return f"{s} / {med} / [{lo}, {hi}] / ±{c}{tail}"


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--task", type=int, default=3)
	ap.add_argument("--log-name", default="pilot")
	ap.add_argument("--out", default=None)
	args = ap.parse_args()

	global CLEAN_SEC_PER_STEP
	CLEAN_SEC_PER_STEP = clean_timings(args.task)
	data = [(t, lbl, c, ls, load(t, args.task, args.log_name)) for t, lbl, c, ls in ARMS]
	data = [d for d in data if d[4]]

	print(f"\n## Pilot task {args.task}  (log-name={args.log_name})\n")
	print("| arm | seeds | width | params | attn GFLOP/batch | final val acc | steps to 90% | steps to 95% | tokens to 95% | train s |")
	print("|---|---|---|---|---|---|---|---|---|---|")
	rows = []
	for tag, lbl, _, _, runs in data:
		s0 = runs[0][2]
		acc = [s["final_val_acc"] for _, _, s in runs]
		t90 = [s["steps_to_90"] for _, _, s in runs]
		t95 = [s["steps_to_95"] for _, _, s in runs]
		k95 = [s["tokens_to_95"] for _, _, s in runs]
		sec = [s["train_seconds"] for _, _, s in runs]
		print(f"| {lbl} | {len(runs)} | {s0['hidden_dim']} | {s0['total_params']:,} | "
			  f"{s0['attn_flops_per_batch']/1e9:.3f} | {fmt(acc, True)} | {fmt(t90)} | {fmt(t95)} | "
			  f"{fmt(k95)} | {CLEAN_SEC_PER_STEP.get(tag, np.mean(sec)/15000)*15000:.0f} |")
		rows.append((lbl, acc, t90, t95, k95, sec))
	print("\ncells are mean / median / [min, max] / ±95% CI\n")

	fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.5))
	fig.patch.set_facecolor("#fcfcfb")
	panels = [
		(axs[0, 0], "step", "val_acc", "gradient step", "validation accuracy (%)", "Accuracy vs steps"),
		(axs[0, 1], "step", "val_loss", "gradient step", "validation loss", "Loss vs steps"),
		(axs[1, 0], "flops", "val_loss", "cumulative training FLOPs", "validation loss", "Loss vs compute"),
		(axs[1, 1], "train_seconds", "val_loss", "training wall-clock (s), uncontended", "validation loss", "Loss vs wall-clock"),
	]
	for ax, xf, yf, xl, yl, title in panels:
		for tag, lbl, color, ls, runs in data:
			y = stack(runs, yf)
			if xf == "flops":
				fpb = runs[0][2]["fwd_flops_per_batch"] * 3.0  # fwd+bwd ~ 3x fwd
				x = stack(runs, "step").mean(axis=0) * fpb
			elif xf == "train_seconds" and tag in CLEAN_SEC_PER_STEP:
				x = stack(runs, "step").mean(axis=0) * CLEAN_SEC_PER_STEP[tag]
			else:
				x = stack(runs, xf).mean(axis=0)
			if yf == "val_loss":  # aggregate in log space: linear mean-CI underflows a log axis
				ly = np.log(np.clip(y, 1e-12, None))
				m, c = np.exp(ly.mean(axis=0)), ci95(ly)
				lo, hi = m * np.exp(-c), m * np.exp(c)
			else:
				m, c = y.mean(axis=0), ci95(y)
				lo, hi = m - c, m + c
			ax.plot(x, m, color=color, linestyle=ls, linewidth=2, label=lbl, zorder=3)
			if y.shape[0] > 1:
				ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0, zorder=2)
		ax.set_xlabel(xl, color=MUTED, fontsize=9)
		ax.set_ylabel(yl, color=MUTED, fontsize=9)
		ax.set_title(title, color=INK, fontsize=11, loc="left", pad=8)
		ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
		ax.set_axisbelow(True)
		ax.set_facecolor("#fcfcfb")
		for sp in ("top", "right"):
			ax.spines[sp].set_visible(False)
		for sp in ("left", "bottom"):
			ax.spines[sp].set_color(GRID)
		ax.tick_params(colors=MUTED, labelsize=8)
		if yf == "val_loss":
			ax.set_yscale("log")
		if xf == "flops":
			ax.set_xscale("log")
	axs[0, 0].axhline(90, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
	axs[0, 0].axhline(95, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
	axs[0, 0].set_ylim(0, 103)
	axs[0, 0].legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
	n = min(len(r) for _, _, _, _, r in data)
	fig.suptitle(f"Task {args.task}: does role-conditioned gather beat matched query-only controls?  "
				 f"({n} seeds, band = 95% CI)", color=INK, fontsize=12.5, x=0.012, ha="left")
	fig.tight_layout(rect=(0, 0, 1, 0.96))
	out = args.out or str(LOSSLOG_DIR.parent / f"pilot_t{args.task}_{args.log_name}.png")
	fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
	print(f"wrote {out}")


if __name__ == "__main__":
	main()
