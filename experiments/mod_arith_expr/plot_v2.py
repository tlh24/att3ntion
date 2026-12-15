"""Summary figure for the v2 sweep: learning-rate sensitivity per task from the grids, and the
30-seed confirmation at each arm's selected cell.
usage: python plot_v2.py [--out results/fig_v2]   (reads results/v2_t{1,5,3}_grid.csv and v2_t{1,5,3}_confirm.csv)"""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='results/fig_v2')
ap.add_argument('--suffix', default='', help="csv suffix, e.g. '_thr1' for the 1%% re-scoring")
ap.add_argument('--thr', default='10%', help='threshold named in the axis labels')
args = ap.parse_args()

matplotlib.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': 0.6, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200, 'savefig.dpi': 400,
    'pdf.fonttype': 42})

ARMS = [('g6', 'graph, 6L (task 1: 2L)', '#2a78d6'), ('g3', 'graph, 3L (task 1: 1L)', '#eb6834'),
        ('hg', 'hypergraph, 3 shared gathers', '#1baf7a'), ('yq', 'hypergraph, $Y_q$ only', '#eda100'),
        ('e256', '3 independent $Y_q$, d256', '#e87ba4'), ('e168', '3 independent $Y_q$, d168', '#4a3aa7')]
TASKS = [('t1', 'task 1: one formula, grokking'), ('t5', 'task 5: 3 formulas, binding'), ('t3', 'task 3: 3 formulas, distractor, random layout')]
LRS = ['3e-4', '1e-3', '3e-3', '1e-2']

def read(path):
    p = Path(path)
    return list(csv.DictReader(open(p))) if p.exists() else []

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), gridspec_kw={'height_ratios': [1.15, 1]})
for j, (task, title) in enumerate(TASKS):
    ax = axes[0, j]
    grid = [r for r in read(f'results/v2_{task}_grid{args.suffix}.csv') if r['task'] == task]
    for arm, label, col in ARMS:
        ys, ok = [], []
        for lr in LRS:
            cells = [r for r in grid if r['arm'] == arm and r['lr'] == lr and r['median_ep'] not in ('nan', '')]
            if not cells:
                ys.append(np.nan); ok.append(False); continue
            best = min(cells, key=lambda r: float(r['median_ep']))
            ys.append(float(best['median_ep'])); ok.append(int(best['n_conv']) >= 0.8 * int(best['n']))
        x = np.arange(len(LRS)); ys = np.array(ys); ok = np.array(ok)
        ax.plot(x, ys, '-', color=col, lw=1.4, label=label if j == 0 else None)
        ax.plot(x[ok], ys[ok], 'o', color=col, ms=4.5, mec='white', mew=0.6)
        ax.plot(x[~ok], ys[~ok], 'o', mfc='white', mec=col, ms=4.5, mew=1.0)
    ax.set_xticks(range(len(LRS))); ax.set_xticklabels(LRS)
    ax.set_yscale('log'); ax.set_yticks([3, 5, 10, 20, 40]); ax.set_yticklabels(['3', '5', '10', '20', '40'])
    ax.set_ylim(2.5, 50); ax.yaxis.set_minor_formatter(NullFormatter()); ax.grid(axis='y', color='0.9', lw=0.5)
    ax.set_title(title, loc='left', pad=4)
    if j == 0:
        ax.set_ylabel(f'median epochs to {args.thr} error\n(5 seeds, best wd per lr)')
    ax.set_xlabel('learning rate')

    ax = axes[1, j]
    conf = [r for r in read(f'results/v2_{task}_confirm{args.suffix}.csv') if r['task'] == task]
    for i, (arm, label, col) in enumerate(ARMS):
        rs = [r for r in conf if r['arm'] == arm]
        if not rs:
            continue
        ep = np.array([float(r['epochs_to_thr']) for r in rs if r['epochs_to_thr'] not in ('', 'None')])
        n = len(rs)
        if len(ep):
            q1, med, q3 = np.percentile(ep, [25, 50, 75])
            ax.plot([q1, q3], [i, i], '-', color=col, lw=1.6, solid_capstyle='butt')
            ax.plot(med, i, 'o', color=col, ms=5, mec='white', mew=0.6)
            ax.text(q3 * 1.15, i, f'{len(ep)}/{n}', va='center', ha='left', fontsize=6.5, color='0.35')
    ax.set_yticks(range(len(ARMS))); ax.set_yticklabels([a[0] for a in ARMS] if j == 0 else [])
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    ax.set_xscale('log'); ax.set_xticks([3, 5, 10, 20, 40]); ax.set_xticklabels(['3', '5', '10', '20', '40'])
    ax.set_xlim(2.5, 60); ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(axis='x', color='0.9', lw=0.5)
    ax.set_xlabel(f'epochs to {args.thr} error, 30 paired seeds' if j == 1 else '')
    if j == 0:
        ax.set_title('confirmation at each arm\'s selected cell (median, IQR, converged/n)' + (' -- cells selected at 10%, re-scored' if args.suffix else ''), loc='left', pad=4)

h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.01))
fig.text(0.01, 0.005, 'filled marker: >= 80% of 5 seeds converged; hollow: fewer. All arms use a learned absolute position embedding.', fontsize=6.5, color='0.35')
fig.tight_layout(rect=(0, 0.02, 1, 0.93))
for ext in ('png', 'pdf'):
    fig.savefig(f'{args.out}.{ext}', bbox_inches='tight', pad_inches=0.03)
print(f'wrote {args.out}.png / .pdf')
