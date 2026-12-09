# Poster C2 figure: the paper's Fig. 3k next to ours, drawn with panel k's geometry (6 x 6 in, same axes, colours
# and markers) so the two can be compared at a glance. Two changes for legibility: the legend sits upper left (lower
# left it would hide the baselines at 0), and Q-learning-novelty's markers are shifted by 4 epochs (SP-novelty's lie on top).
#
# python poster_fig_c2.py --pdf ../NEO_paper.pdf --runs results_psi/fix_comparison/paper_settings --out ../NEO_poster/images
#   writes fig3k_paper.png (panel k cut from the PDF, unchanged) and fig3k_ours.png
import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper'))
from digitize_fig3k import fig3_from_pdf, SERIES, N_EPOCHS, X_TICKS, Y_TICKS

PANEL_K_WITH_AXES = (1140, 1330, 1740, 1930)  # panel k incl. title, tick labels and axis labels (page 8 image, px)
K = {'neo': 4, 'qlnov': 4, 'sp': 4}
LABEL = {'neo': 'NEO', 'qlnov': 'Q-learning-novelty', 'sp': 'SP-novelty'}
RNG = np.random.default_rng(0)


def load(folder, m, seeds=range(20)):
    files = [os.path.join(folder, f'nyc_{m}_k{K[m]}_seed{s}.pkl') for s in seeds]
    return np.array([pickle.load(open(f, 'rb'))['eval_returns'] for f in files], float)


def ci95(runs, n_boot=10000):
    i = RNG.integers(0, runs.shape[0], (n_boot, runs.shape[0]))
    means = runs[i].mean(1)
    return np.percentile(means, 2.5, 0), np.percentile(means, 97.5, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pdf', required=True)
    p.add_argument('--runs', required=True, help='folder with nyc_<method>_k4_seed<s>.pkl, seeds 0-19')
    p.add_argument('--title', default='Ours (paper settings, 20 seeds)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    fig3_from_pdf(a.pdf).crop(PANEL_K_WITH_AXES).save(os.path.join(a.out, 'fig3k_paper.png'))

    # the paper's look: serif (Computer Modern) at 14 pt, matplotlib's default margins
    matplotlib.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                                'axes.unicode_minus': False, 'axes.formatter.use_mathtext': True, 'font.size': 14})
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    x = np.arange(N_EPOCHS)
    for (m, rgb), marker, every in zip(SERIES, ['o', 's', 'D'], [8, (4, 8), 8]):
        runs = load(a.runs, m)
        col = np.array(rgb) / 255
        lo, hi = ci95(runs)
        ax.fill_between(x, lo, hi, facecolor=col, edgecolor=col, alpha=0.15)
        ax.plot(x, runs.mean(0), color=col, marker=marker, markevery=every, label=LABEL[m])
        print(f'{m}: AUC {runs.mean():.1f}')
    ax.set_xlim(-6.2, 130.2)
    ax.set_ylim(-16.5, 124.8)
    ax.set_xticks(X_TICKS)
    ax.set_yticks(Y_TICKS[::-1])
    ax.grid(True)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Reward')
    ax.set_title(a.title)
    ax.legend(loc='upper left')
    out = os.path.join(a.out, 'fig3k_ours.png')
    fig.savefig(out, dpi=300)
    print('saved', out, 'and fig3k_paper.png')


if __name__ == '__main__':
    main()
