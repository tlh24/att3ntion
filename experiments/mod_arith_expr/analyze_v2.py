"""Summarise the learned-position grids: epochs to 10% held-out error per (task, arm, lr, wd),
one pre-registered selection rule per arm, and the width of the learning-rate range.

usage: python analyze_v2.py RUN_DIR [RUN_DIR ...] [--thr 0.10] [--csv out.csv]
Reads stdout_<tag>_r<seed>.log, tag = t<task>_<arm>_l<lr>_w<wd>; the per-epoch
'Validation Loss: ..., accuracy ...' lines are the held-out-inputs metric and the
'Formula-heldout ...' lines the held-out-formulas metric (task 3 only)."""
import argparse, glob, re, collections
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('dirs', nargs='+')
ap.add_argument('--thr', type=float, default=0.10, help='held-out top-1 error threshold')
ap.add_argument('--csv', default='')
ap.add_argument('--runs-csv', default='', help='also write one row per run (task, arm, lr, wd, seed, epochs, final errors)')
ap.add_argument('--min-frac', type=float, default=0.8, help='fraction of seeds that must converge for a cell to count')
ap.add_argument('--budget', type=int, default=0, help='epoch budget; a run with fewer epochs logged that has not converged is still running and is skipped')
args = ap.parse_args()

LRS = ['3e-4', '1e-3', '3e-3', '1e-2']; WDS = ['1e-3', '1e-2', '1e-1']

def epochs_to(accs, thr):
    for i, a in enumerate(accs):
        if 1 - a / 100 < thr:
            return i + 1
    return None

runs = collections.defaultdict(list)   # (task, arm, lr, wd) -> list of (seed, ep_inputs, ep_formulas, final_err, final_err_f, n_epochs)
for d in args.dirs:
    for f in glob.glob(str(Path(d) / 'stdout_*.log')):
        m = re.match(r'stdout_([tc]\d|p3d\d)_(\w+?)_l([\deE.+-]+)_w([\deE.+-]+)_r(\d+)\.log', Path(f).name)
        if not m:
            continue
        task, arm, lr, wd, seed = m.groups()
        task = 't' + task[1:] if task.startswith('c') else task  # c<N> = confirmation runs of task N
        txt = Path(f).read_text(errors='ignore')
        va = [float(x) for x in re.findall(r'^Validation Loss: [\d.eE+-]+, accuracy ([\d.eE+-]+)', txt, re.M)]
        fa = [float(x) for x in re.findall(r'^Formula-heldout Loss: [\d.eE+-]+, accuracy ([\d.eE+-]+)', txt, re.M)]
        if not va or (args.budget and len(va) < args.budget and epochs_to(va, args.thr) is None):
            continue
        runs[(task, arm, lr, wd)].append((int(seed), epochs_to(va, args.thr), epochs_to(fa, args.thr) if fa else None,
                                          1 - va[-1] / 100, (1 - fa[-1] / 100) if fa else None, len(va)))

rows = []
for task in sorted({k[0] for k in runs}):
    arms = sorted({k[1] for k in runs if k[0] == task})
    print(f"\n=== {task}: median epochs to held-out error < {args.thr} (converged/n) ===")
    for arm in arms:
        print(f"\n  {arm:6s}" + ''.join(f"{'wd=' + w:>16s}" for w in WDS))
        best = None
        for lr in LRS:
            line = f"  lr={lr:<5s}"
            for wd in WDS:
                rs = runs.get((task, arm, lr, wd), [])
                if not rs:
                    line += f"{'--':>16s}"; continue
                ep = [r[1] for r in rs if r[1] is not None]
                med = np.median(ep) if ep else np.nan
                frac = len(ep) / len(rs)
                line += f"{(f'{med:.1f}' if ep else '  x '):>10s} {len(ep)}/{len(rs)}".rjust(16)
                rows.append(dict(task=task, arm=arm, lr=lr, wd=wd, n=len(rs), n_conv=len(ep), median_ep=med,
                                 median_final_err=np.median([r[3] for r in rs]),
                                 median_ep_formulas=np.median([r[2] for r in rs if r[2] is not None]) if any(r[2] for r in rs) else np.nan,
                                 median_final_err_formulas=np.median([r[4] for r in rs if r[4] is not None]) if any(r[4] is not None for r in rs) else np.nan))
                if frac >= args.min_frac and ep and (best is None or med < best[0]):
                    best = (med, lr, wd, len(ep), len(rs))
            print(line)
        # lr range: an lr "works" if some wd converges >= min_frac of seeds
        ok = [lr for lr in LRS if any(len([r for r in runs.get((task, arm, lr, wd), []) if r[1] is not None]) >= args.min_frac * max(1, len(runs.get((task, arm, lr, wd), [])))
                                     and runs.get((task, arm, lr, wd)) for wd in WDS)]
        print(f"  -> working lr values: {ok} (width {len(ok)}/{len(LRS)})")
        if best:
            print(f"  -> selected cell (fastest median among cells with >= {args.min_frac:.0%} converged): lr={best[1]} wd={best[2]} median {best[0]:.1f} ep ({best[3]}/{best[4]})")
        else:
            print("  -> no cell reaches the convergence criterion")

if args.runs_csv:
    import csv
    with open(args.runs_csv, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['task', 'arm', 'lr', 'wd', 'seed', 'epochs_to_thr', 'epochs_to_thr_formulas', 'final_err', 'final_err_formulas', 'n_epochs'])
        for (task, arm, lr, wd), rs in sorted(runs.items()):
            for r in sorted(rs):
                w.writerow([task, arm, lr, wd, *r])
    print(f"wrote {args.runs_csv}")

if args.csv:
    import csv
    with open(args.csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {args.csv}")
