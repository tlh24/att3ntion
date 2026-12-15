"""Training and held-out curves for the 30-seed confirmation runs (per-epoch means; median across seeds
with interquartile band). Reads results/v2_curves.tgz written from the pods' losslogs and stdout.
usage: python plot_curves.py [--out results/fig_v2_curves]"""
import argparse, io, re, tarfile, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ap = argparse.ArgumentParser()
ap.add_argument('--tgz', default='results/v2_curves.tgz')
ap.add_argument('--out', default='results/fig_v2_curves')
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
TASKS = [('t1', 'task 1: one formula, grokking'), ('t5', 'task 5: 3 formulas, binding'), ('t3', 'task 3: distractor, random layout')]
COLS = [('train_loss', 'training loss (per-epoch mean)'), ('val_loss', 'held-out loss'), ('val_err', 'held-out top-1 error')]
FLOOR = 3e-5   # held-out values are logged to 1e-4; exact zeros are drawn here and the tick reads 0

runs = collections.defaultdict(list)   # (task, arm) -> list of arrays [epoch, train_loss, train_err, val_loss, val_acc, ...]
with tarfile.open(args.tgz) as tf:
    for m in tf.getmembers():
        mm = re.match(r'\./([tc]\d)_(\w+?)_l', m.name)
        if not mm:
            continue
        task, arm = mm.groups(); task = 't' + task[1:]
        a = np.genfromtxt(io.TextIOWrapper(tf.extractfile(m)), delimiter=',', names=True)
        runs[(task, arm)].append(a)

fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.6))
for i, (task, title) in enumerate(TASKS):
    for j, (col, ylab) in enumerate(COLS):
        ax = axes[i, j]
        for arm, label, color in ARMS:
            rs = runs.get((task, arm), [])
            if not rs:
                continue
            n = min(len(a) for a in rs)
            if col == 'val_err':
                M = np.vstack([1 - a['val_acc'][:n] / 100 for a in rs])
            else:
                M = np.vstack([a[col][:n] for a in rs])
            M = np.maximum(M, FLOOR)
            ep = np.arange(1, n + 1)
            ax.fill_between(ep, np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0), color=color, alpha=0.15, lw=0)
            ax.plot(ep, np.median(M, axis=0), color=color, lw=0.9, label=label if (i == 0 and j == 0) else None)
        ax.set_yscale('log'); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(1, 64 if task != 't5' else 32)
        ax.set_ylim(FLOOR * 0.7, 12)
        ax.set_yticks([FLOOR, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
        ax.set_yticklabels(['0' if col != 'train_loss' else r'$\leq 3{\cdot}10^{-5}$', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '$10^{0}$', '$10^{1}$'])
        if col == 'val_err':
            xr = ax.get_xlim()[1]
            for thr, lab in ((0.10, '10%'), (0.01, '1%')):
                ax.axhline(thr, color='0.45', lw=0.6, ls=':')
                ax.text(xr, thr * 1.25, lab, ha='right', va='bottom', fontsize=6, color='0.4')
        ax.grid(axis='y', color='0.92', lw=0.5)
        if i == 2: ax.set_xlabel('epoch')
        if j == 0: ax.set_ylabel(title.split(':')[0] + '\n' + ylab, fontsize=7.5)
        else: ax.set_ylabel(ylab, fontsize=7.5)
        if j == 1: ax.set_title(title, loc='center', pad=4)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.003, 'Each line is the median over 25-30 training runs of one model (one run per seed) at that model\'s best learning rate and weight decay; the shaded band holds the middle half of the runs.\n'
         'Task 1 runs 64 epochs with 30 seeds; task 5 runs 32 epochs and task 3 runs 64, each with 25 seeds. Held-out accuracy is recorded to 4 decimals.', fontsize=6.3, color='0.35')
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
for ext in ('png', 'pdf'):
    fig.savefig(f'{args.out}.{ext}', bbox_inches='tight', pad_inches=0.03)
print(f'wrote {args.out}.png / .pdf')
