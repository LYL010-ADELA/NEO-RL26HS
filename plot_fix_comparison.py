# Figures for the section "effect of correcting the authors' code" (runs from run_fix_comparison.sh).
# python plot_fix_comparison.py [--results /work/.../fix_comparison]
# Writes into plots_fix_comparison/:
#   fix_effect_curves.pdf    coverage and evaluation return over training: authors' code (dashed), corrected (solid), authors' code with the paper's settings (dotted)
#   fix_effect_summary.pdf   final coverage and mean evaluation return (AUC) per method and version, 95% CI
#   summary.md               the numbers behind the figures
import os
import glob
import pickle
import argparse
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy import stats
from run_nyc import METHODS as RUN_METHODS
from Many_Streets_Eval import METHOD_COLORS

LABELS = {'neo': 'NEO', 'neo1': 'NEO (first ev.)', 'sp': 'SP-novelty', 'qlnov': 'Q-learning-novelty'}
VERSIONS = {'original': ("authors' code", '--'), 'fixed': ('corrected code', '-'), 'paper_settings': ("authors' code, paper settings", ':')}
# bar style per version: (alpha, hatch)
BAR_STYLE = {'original': (0.45, '///'), 'fixed': (1.0, None), 'paper_settings': (0.75, '...')}
TEXT, TEXT_2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
OUT_DIR = 'plots_fix_comparison'
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'text.usetex': False, 'font.size': 10, 'axes.titlesize': 11,
    'text.color': TEXT, 'axes.labelcolor': TEXT_2, 'xtick.color': TEXT_2, 'ytick.color': TEXT_2,
    'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
    'lines.linewidth': 1.8, 'legend.frameon': False,
})


def load(results_dir):
    # -> runs[version][method] = list of result dicts, sorted by seed
    runs = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(os.path.join(results_dir, '*', '*_seed*.pkl'))):
        with open(f, 'rb') as fh:
            r = pickle.load(fh)
        runs[r['version']][r['method']].append(r)
    for v in runs:
        for m in runs[v]:
            runs[v][m].sort(key=lambda r: r['seed'])
    return runs


def mean_ci(x):
    # mean and half-width of the 95% t-interval over seeds (axis 0)
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    half = np.zeros(x.shape[1:]) if n < 2 else stats.t.ppf(0.975, n - 1) * x.std(axis=0, ddof=1) / np.sqrt(n)
    return x.mean(axis=0), half


def coverage(rs):
    return np.array([100 * np.asarray(r['node_counts'], float) / r['n_nodes'] for r in rs])


def returns(rs):
    return np.array([np.asarray(r['eval_returns'], float) for r in rs])


def plot_curves(runs, methods):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (get, ylabel, title) in zip(axes, [(coverage, 'States discovered (%)', 'Exploration coverage'),
                                               (returns, 'Evaluation return', 'Evaluation return (100 = goal reached)')]):
        for m in methods:
            for v, (vlabel, ls) in VERSIONS.items():
                if m not in runs[v]:
                    continue
                y = get(runs[v][m])
                x = np.arange(y.shape[1]) * runs[v][m][0]['eval_interval'] / 1000
                mean, half = mean_ci(y)
                ax.plot(x, mean, color=METHOD_COLORS[m], ls=ls)
                if v == 'fixed':  # bands for the corrected code only, so the panel stays readable
                    ax.fill_between(x, np.clip(mean - half, 0, 100), np.clip(mean + half, 0, 100), color=METHOD_COLORS[m], alpha=0.12, linewidth=0)
        ax.set_ylim(-2, 102)
        ax.set_xlim(0, None)
        ax.set_xlabel('Training steps (thousands)')
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left')
    handles = [Line2D([], [], color=METHOD_COLORS[m], label=LABELS[m]) for m in methods]
    handles += [Line2D([], [], color=TEXT_2, ls=ls, label=vlabel) for vlabel, ls in VERSIONS.values()]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    n = len(next(iter(runs['fixed'].values()), []))
    fig.text(0.5, -0.02, f'NYC (frozen graph), mean over {n} seeds, band: 95% confidence interval (corrected code). '
             "Corrected code: options end with the episode, SP-novelty distances fixed, dead ends counted, greedy evaluation (DEVIATIONS.md B1-B6). "
             "Paper settings: the authors' code with the paper's evaluation (epsilon = 0), option exploration, option initialisation and start/goal rule (S1-S4).",
             ha='center', va='top', fontsize=8.5, color=TEXT_2, wrap=True)
    fig.tight_layout()
    save(fig, 'fix_effect_curves.pdf')


def plot_summary(runs, methods):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    versions = [v for v in VERSIONS if runs[v]]
    width = 0.8 / len(versions) - 0.02
    for ax, (get, xlabel, title) in zip(axes, [(lambda rs: coverage(rs)[:, -1], 'States discovered after training (%)', 'Final coverage'),
                                               (lambda rs: returns(rs).mean(axis=1), 'Mean evaluation return over training (AUC)', 'Evaluation return (AUC)')]):
        for i, m in enumerate(methods):
            for j, v in enumerate(versions):
                if m not in runs[v]:
                    continue
                vals = get(runs[v][m])
                mean, half = mean_ci(vals[:, None])
                y = i + (j - (len(versions) - 1) / 2) * (width + 0.02)
                alpha, hatch = BAR_STYLE[v]
                ax.barh(y, mean[0], height=width, color=METHOD_COLORS[m], alpha=alpha, hatch=hatch, edgecolor=SURFACE, linewidth=0)
                ax.errorbar(mean[0], y, xerr=[[mean[0] - max(0, mean[0] - half[0])], [min(100, mean[0] + half[0]) - mean[0]]],
                            color=TEXT_2, lw=1, capsize=2, zorder=4)
                ax.annotate(f'{mean[0]:.0f}', (min(100, mean[0] + half[0]), y), xytext=(4, 0), textcoords='offset points',
                            va='center', fontsize=8, color=TEXT_2)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([LABELS[m] for m in methods])
        ax.tick_params(axis='y', length=0)
        ax.invert_yaxis()
        ax.set_xlim(0, 110)
        ax.set_xticks(range(0, 101, 20))
        ax.grid(axis='y', visible=False)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc='left')
    handles = [Patch(facecolor=TEXT_2, alpha=BAR_STYLE[v][0], hatch=BAR_STYLE[v][1], edgecolor=SURFACE, label=VERSIONS[v][0]) for v in versions]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.02, 'NYC (frozen graph), bars: mean over seeds, error bars: 95% confidence interval.',
             ha='center', va='top', fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    save(fig, 'fix_effect_summary.pdf')


def write_summary(runs, methods):
    lines = ['| method | version | seeds | final coverage (%) | AUC (mean eval return) | seeds ever reaching the goal in evaluation |',
             '|---|---|---|---|---|---|']
    for m in methods:
        for v, (vlabel, _) in VERSIONS.items():
            if m not in runs[v]:
                continue
            cov, ret = coverage(runs[v][m])[:, -1], returns(runs[v][m])
            (cm, ch), (am, ah) = mean_ci(cov[:, None]), mean_ci(ret.mean(axis=1)[:, None])
            lines.append(f'| {LABELS[m]} | {vlabel} | {len(cov)} | {cm[0]:.1f} ± {ch[0]:.1f} | {am[0]:.1f} ± {ah[0]:.1f} | {(ret.max(axis=1) > 0).sum()}/{len(ret)} |')
    text = '# Authors\' code vs corrected code vs authors\' code with paper settings (NYC)\n\n± = half-width of the 95% t-interval over seeds.\n\n' + '\n'.join(lines) + '\n'
    with open(os.path.join(OUT_DIR, 'summary.md'), 'w') as f:
        f.write(text)
    print(text)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results', default=os.environ.get('FIX_COMPARISON_DIR', '/work/cewallar/PhD_UZH/Reinforcement_Learning_NEO/fix_comparison'))
    a = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    runs = load(a.results)
    methods = [m for m in RUN_METHODS if m in LABELS and any(m in runs[v] for v in VERSIONS)]
    plot_curves(runs, methods)
    plot_summary(runs, methods)
    write_summary(runs, methods)
