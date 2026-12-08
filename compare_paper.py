# Compare our NYC runs (run_nyc.py) with the paper's Fig. 3k, read back from the figure by paper/digitize_fig3k.py.
#
# python compare_paper.py      -> analysis/nyc/paper_vs_ours.png, printed tables (used in COMPARISON_WITH_PAPER.md)
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from analyze_nyc import load, METHODS, INK, MUTED, GRID

OUT = os.path.join('analysis', 'nyc')
NAMES = ['neo', 'qlnov', 'sp']          # methods shown in Fig. 3k, in its draw order
LATER = {'neo': ['qlnov', 'sp'], 'qlnov': ['sp'], 'sp': []}
COLOR = {m: c for m, _, c in METHODS}
LABEL = {m: l for m, l, _ in METHODS}
RNG = np.random.default_rng(1)
N_BOOT = 5000


def paper_curves():
    """Best estimate, lower and upper bound per epoch for each method in Fig. 3k.

    Visible epochs: the digitized value snapped to the nearest multiple of 10 (all visible values lie on that grid,
    see grid_check). Hidden epochs (under the legend, or under a series drawn later): bounds [0, upper], where upper
    is 10 under the legend (anything higher would show above it) or the value of the series drawn on top.
    Best estimate for hidden epochs: the digitized value, except under the legend's handle column (epochs 0-12),
    which cannot be read at all; there we use 10 for all three methods, because the three shaded bands overlap
    with a half-width of about 18.6 there, i.e. each method has one run out of ten that already solves the task."""
    meta = json.load(open(os.path.join(OUT, 'paper_fig3k_meta.json')))
    rows = list(csv.DictReader(open(os.path.join(OUT, 'paper_fig3k.csv'))))
    raw = {m: np.array([float(r[m]) for r in rows]) for m in NAMES}
    occ = {m: np.array([r[m + '_occluded'] == '1' for r in rows]) for m in NAMES}
    snap = {m: np.clip(np.round(raw[m] / 10) * 10, 0, 100) for m in NAMES}
    epochs = np.arange(len(rows))
    under_legend = epochs <= meta['legend_epochs'][1]
    best, lo, hi = {}, {}, {}
    for m in NAMES:
        b, l, h = snap[m].copy(), snap[m].copy(), snap[m].copy()
        for j in np.where(occ[m])[0]:
            cover = [snap[k][j] for k in LATER[m] if abs(raw[k][j] - raw[m][j]) <= 3]
            h[j] = max(cover + ([10.0] if under_legend[j] else []) + [0.0])
            l[j] = 0.0
            if raw[m][j] < 0:          # legend handle column: unreadable
                b[j] = 10.0
        best[m], lo[m], hi[m] = b, l, h
    return raw, occ, best, lo, hi, meta


def grid_check(raw, occ, m):
    """Are the visible digitized values of method m on a 10-grid (n = 10 runs) or on a 5-grid (n = 20 runs)?"""
    v = raw[m][~occ[m]]
    off10 = np.abs(v - np.round(v / 10) * 10)
    return len(v), float((off10 <= 2).mean()), float((np.abs(off10 - 5) <= 2).mean())


def our_runs(seeds=range(20)):
    runs = load(os.path.join('results', 'nyc'), 'nyc')
    return {m: np.array([runs[m][s]['eval_returns'] for s in seeds], float) for m in NAMES}


def first_reach(curve, level):
    idx = np.where(curve >= level)[0]
    return float(idx[0]) if idx.size else np.nan


def metrics(curve):
    return dict(auc=curve.mean(), e25=curve[:25].mean(), e25_50=curve[25:50].mean(), e50_end=curve[50:].mean(),
                final=curve[-10:].mean(), first50=first_reach(curve, 50), first90=first_reach(curve, 90))


def boot_metrics(runs):
    """Point estimate and 95 % bootstrap CI (resampling seeds) of every metric."""
    point = metrics(runs.mean(0))
    idx = RNG.integers(0, runs.shape[0], size=(N_BOOT, runs.shape[0]))
    bs = [metrics(runs[i].mean(0)) for i in idx]
    ci = {k: (np.nanpercentile([b[k] for b in bs], 2.5), np.nanpercentile([b[k] for b in bs], 97.5)) for k in point}
    never = {k: float(np.mean([np.isnan(b[k]) for b in bs])) for k in point}
    return point, ci, never


def per_epoch_ci(runs):
    idx = RNG.integers(0, runs.shape[0], size=(N_BOOT, runs.shape[0]))
    means = runs[idx].mean(1)
    return np.percentile(means, 2.5, 0), np.percentile(means, 97.5, 0)


def fmt(x, nd=1):
    return '-' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


def figure(best, lo, hi, occ, ours, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), dpi=160, sharey=True)
    x = np.arange(len(best['neo']))
    for ax, m in zip(axes, NAMES):
        l95, h95 = per_epoch_ci(ours[m])
        ax.fill_between(x, l95, h95, color=COLOR[m], alpha=0.18, linewidth=0)
        ax.plot(x, ours[m].mean(0), color=COLOR[m], linewidth=2, label='ours: mean of 20 seeds, 95% CI')
        hid = occ[m]
        ax.fill_between(x, lo[m], hi[m], where=hid, step='mid', color=MUTED, alpha=0.25, linewidth=0,
                        label='paper: hidden in the figure (bounds)')
        ax.plot(x, best[m], color=INK, linewidth=1.3, linestyle=(0, (4, 2)), label='paper Fig. 3k (digitized)')
        ax.set_title(LABEL[m], color=INK, fontsize=10.5, loc='left')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel('epoch (= 2,000 steps)', color=INK, fontsize=9)
        ax.set_xlim(0, 124)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel('evaluation return (goal = 100)', color=INK, fontsize=9)
    for ax, loc in zip(axes, ['lower right', 'upper left', 'upper right']):   # each in its panel's empty corner
        ax.legend(frameon=False, fontsize=7.6, loc=loc, labelcolor=INK)
    fig.text(0.01, 0.01, 'Paper curve read back from the Fig. 3k image (paper/digitize_fig3k.py); '
             'grey = epochs hidden by the legend or another curve, shown as lower/upper bounds.',
             color=MUTED, fontsize=7.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


if __name__ == '__main__':
    raw, occ, best, lo, hi, meta = paper_curves()
    ours20, ours10 = our_runs(range(20)), our_runs(range(10))
    figure(best, lo, hi, occ, ours20, os.path.join(OUT, 'paper_vs_ours.png'))

    for m in NAMES:
        n, on10, on5 = grid_check(raw, occ, m)
        our_odd5 = float((np.abs(ours20[m].mean(0) % 10 - 5) < 1e-9).mean())
        print(f'grid check {m}: {n} visible paper values; within 2 of a multiple of 10: {on10:.1%}, '
              f'within 2 of an odd multiple of 5: {on5:.1%}; our 20-seed mean is an odd multiple of 5 at {our_odd5:.1%} of epochs')
    print('hidden epochs per method:', {m: int(occ[m].sum()) for m in NAMES})

    keys = [('auc', 'AUC (mean over 125 epochs)'), ('e25', 'mean, epochs 0-24 (before options)'),
            ('e25_50', 'mean, epochs 25-49'), ('e50_end', 'mean, epochs 50-124'), ('final', 'final (last 10 epochs)'),
            ('first50', 'first epoch with mean >= 50'), ('first90', 'first epoch with mean >= 90')]
    for m in NAMES:
        pb, pl, ph = metrics(best[m]), metrics(lo[m]), metrics(hi[m])
        o, ci, never = boot_metrics(ours20[m])
        o10 = metrics(ours10[m].mean(0))
        # what-if: 9 of 10 tasks like ours (seeds 0-8) plus one task solved at every epoch (as the paper's curves suggest)
        whatif = metrics((ours20[m][:9].sum(0) + 100) / 10)
        print(f'\n### {LABEL[m]}')
        print('| metric | paper (digitized) [bounds] | ours, 20 seeds [95% CI] | ours, seeds 0-9 | what-if: seeds 0-8 + one always-solved task |')
        print('|---|---|---|---|---|')
        for k, name in keys:
            lo_b, hi_b = min(pl[k], ph[k]), max(pl[k], ph[k])
            bounds = '' if (np.isnan(lo_b) or abs(hi_b - lo_b) < 0.05) else f' [{fmt(lo_b)}, {fmt(hi_b)}]'
            if never[k] >= 0.5:
                ours_txt = 'never' + (f' (reached in {1 - never[k]:.1%} of resamples)' if never[k] < 0.99 else '')
            else:
                nv = f'; never in {never[k]:.0%} of resamples' if never[k] > 0 else ''
                ours_txt = f'{fmt(o[k])} [{fmt(ci[k][0])}, {fmt(ci[k][1])}{nv}]'
            never_txt = lambda x: 'never' if np.isnan(x) else fmt(x)
            print(f'| {name} | {never_txt(pb[k])}{bounds} | {ours_txt} | {never_txt(o10[k])} | {never_txt(whatif[k])} |')
        l95, h95 = per_epoch_ci(ours20[m])
        vis = ~occ[m]
        inside = ((best[m] >= l95) & (best[m] <= h95))[vis].mean()
        above = (best[m] > h95)[vis].mean()
        print(f'per-epoch: paper value inside our 95% CI at {inside:.0%} of visible epochs, above it at {above:.0%}')

    # NEO's lead over the better baseline: the paper's actual claim for NYC
    print('\n### NEO lead over the better baseline (AUC)')
    lead = lambda c: c['neo'].mean() - max(c['qlnov'].mean(), c['sp'].mean())
    lead_lo = lo['neo'].mean() - max(hi['qlnov'].mean(), hi['sp'].mean())
    lead_hi = hi['neo'].mean() - max(lo['qlnov'].mean(), lo['sp'].mean())
    print(f'paper: NEO {best["neo"].mean():.1f}, better baseline {max(best["qlnov"].mean(), best["sp"].mean()):.1f}, '
          f'lead {lead(best):.1f} (bounds from hidden epochs: {lead_lo:.1f} to {lead_hi:.1f})')
    idx = RNG.integers(0, 20, size=(N_BOOT, 20))
    bs = [ours20['neo'][i].mean() - max(ours20['qlnov'][i].mean(), ours20['sp'][i].mean()) for i in idx]
    print(f'ours: lead {lead({m: ours20[m].mean(0) for m in NAMES}):.1f} [{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]')

    # Our CI only covers our own sampling noise. The paper's curve is itself a mean of ~10 runs, so we also test
    # the difference against both errors, assuming the paper's runs vary between seeds as much as ours do.
    print('\n### Paper minus ours, allowing for sampling noise on both sides (paper n = 10, ours n = 20)')
    print('| quantity | paper | ours | difference | between-seed sd (ours) | combined SE | z |')
    print('|---|---|---|---|---|---|---|')
    per_seed_lead = ours20['neo'].mean(1) - np.maximum(ours20['qlnov'].mean(1), ours20['sp'].mean(1))
    tests = [('NEO, AUC', 'neo', 0, 125), ('NEO, epochs 25-49', 'neo', 25, 50), ('NEO, epochs 50-124', 'neo', 50, 125),
             ('NEO, final (last 10)', 'neo', 115, 125), ('Q-learning-novelty, AUC', 'qlnov', 0, 125),
             ('SP-novelty, AUC', 'sp', 0, 125)]
    rows = [(name, best[m][a:b].mean(), ours20[m][:, a:b].mean(1)) for name, m, a, b in tests]
    rows.append(('NEO lead over better baseline, AUC', lead(best), per_seed_lead))
    for name, p, per_seed in rows:
        sd = per_seed.std(ddof=1)
        se = np.sqrt(sd ** 2 / 20 + sd ** 2 / 10)
        z = (p - per_seed.mean()) / se if se > 0 else np.inf
        print(f'| {name} | {p:.1f} | {per_seed.mean():.1f} | {p - per_seed.mean():+.1f} | {sd:.1f} | {se:.1f} | '
              f'{"all 20 seeds are 0" if np.isinf(z) else f"{z:+.2f}"} |')
