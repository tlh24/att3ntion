import argparse, glob, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

ARMS = [('g', 'graph, 6 layers', '#C44E52'),
        ('hg', 'hypergraph, 3 layers', '#4C72B0')]

matplotlib.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 200, 'savefig.dpi': 400, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', required=True)
ap.add_argument('--tag', default='t3')
ap.add_argument('--out', default='fig')
ap.add_argument('--smooth', type=int, default=2048)
ap.add_argument('--yscale', default='log', choices=['log','linear'])
ap.add_argument('--frac', type=float, default=1.0,
                help='fraction of replicates to draw (evenly spaced by seed, not cherry-picked)')
args = ap.parse_args()

k = 1 - np.cos(np.linspace(0, 2 * np.pi, args.smooth))
k /= k.sum()

def loge_axis(ax):
    if args.yscale == 'linear':
        ax.set_ylim(bottom=0)
        return
    ax.set_yscale('log', base=np.e)
    ax.yaxis.set_major_locator(LogLocator(base=np.e, subs=(1.0,)))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"$e^{{{int(np.round(np.log(v)))}}}$"))

fig_t, ax_t = plt.subplots(figsize=(5.0, 3.2))
fig_v, ax_v = plt.subplots(figsize=(5.0, 3.2))

for arm, label, col in ARMS:
    first = True
    files = sorted(glob.glob(str(Path(args.run_dir) / f"losslog_{arm}_{args.tag}_r*.txt")),
                   key=lambda p_: int(re.search(r'_r(\d+)\.txt$', p_).group(1)))
    if args.frac < 1.0:
        stride = max(1, int(round(1 / args.frac)))
        files = files[::stride]
    for f in files:
        step, tl = np.loadtxt(f, usecols=(0, 1)).T
        ax_t.plot(step, np.convolve(tl, k, mode='same'), color=col, lw=0.7,
                  alpha=0.8, label=label if first else None, solid_joinstyle='round')

        log = Path(f).with_name(Path(f).name.replace('losslog_', 'stdout_').replace('.txt', '.log'))
        vl = [float(v) for v in re.findall(r'Validation Loss: ([\d.eE+-]+)', log.read_text(errors='ignore'))] \
            if log.exists() else []
        if vl:
            spe = (step[-1] + 1) / len(vl)
            ax_v.plot(np.arange(1, len(vl) + 1) * spe, vl, color=col, lw=0.7,
                      alpha=0.8, label=label if first else None)
        first = False

for ax, ylab, title in ((ax_t, 'Training loss', 'Training loss'),
                        (ax_v, 'Held-out loss', 'Held-out loss')):
    loge_axis(ax)
    ax.set_xlabel('Gradient step')
    ax.set_ylabel(ylab)
    ax.set_title(title, loc='left', pad=4)
    leg = ax.legend(loc='upper right' if args.yscale == 'linear' else 'lower left')
    for h in leg.get_lines():
        h.set_linewidth(1.6); h.set_alpha(1.0)
    if args.frac < 1.0:
        yy, vv = (0.02, 'bottom') if args.yscale == 'linear' else (0.97, 'top')
        ax.text(0.99, yy, f'showing every {max(1, int(round(1/args.frac)))}th seed',
                transform=ax.transAxes, ha='right', va=vv, fontsize=6.5, color='0.45')

for fig, name in ((fig_t, 'train'), (fig_v, 'val')):
    fig.tight_layout(pad=0.4)
    for ext in ('png', 'pdf'):
        fig.savefig(f"{args.out}_{name}.{ext}", bbox_inches='tight', pad_inches=0.02)
    print(f"wrote {args.out}_{name}.png / .pdf")
