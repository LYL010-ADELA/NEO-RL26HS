# Results of run_ablation_batch.sh (one bug fix at a time, Q-learning-novelty bonus) and of the eigen-options runs.
# Every configuration is compared with the authors' code on the same 20 tasks (same seed = same start and goal).
#
# python analyze_ablation.py > analysis/nyc/ablation_output.txt
import os
import re
import glob
import pickle
import numpy as np
from scipy.stats import wilcoxon

SEEDS = range(20)
RNG = np.random.default_rng(0)
K = {'neo': 4, 'neo1': 1, 'sp': 4, 'qlnov': 4}
NAME = {'neo': 'NEO', 'neo1': 'NEO (first ev.)', 'sp': 'SP-novelty', 'qlnov': 'Q-learning-novelty'}
PAPER = {'neo': 64.1, 'sp': 11.4, 'qlnov': 20.1}  # AUC digitized from Fig. 3k (analysis/nyc/COMPARISON_WITH_PAPER.md)
AUTHORS = os.path.join('results', 'authors_env')  # authors' code, same machine and env (run_authors_env.sh)
FOLDERS = [('authors\' code (no fix)', AUTHORS)] + \
          [(f'only {b}', os.path.join('results', 'ablation', f'fix-only-{b}')) for b in ('B1', 'B2', 'B3', 'B4', 'B5', 'B6')] + \
          [('only B3, dead ends only (goal uncounted)', os.path.join('results', 'ablation', 'fix-only-B3dead'))] + \
          [(f'all but {b}', os.path.join('results', 'ablation', f'fix-all-but-{b}')) for b in ('B1', 'B2', 'B3', 'B4')] + \
          [('all fixes', os.path.join('results', 'fix_comparison', 'fixed'))]


def load(folder, m, seeds=SEEDS):
    runs = {}
    for s in seeds:
        f = os.path.join(folder, f'nyc_{m}_k{K[m]}_seed{s}.pkl')
        if os.path.exists(f):
            with open(f, 'rb') as fh:
                runs[s] = pickle.load(fh)
    return runs


def boot(x):
    x = np.asarray(x, float)
    i = RNG.integers(0, len(x), (10000, len(x)))
    return np.percentile(x[i].mean(1), [2.5, 97.5])


def n_nodes(r):
    return r.get('n_nodes') or len(r['visitation'])


def summary(runs, base):
    """AUC [CI], change vs the authors' code on the same seeds, seeds ever solved, coverage, AUC by phase."""
    ss = sorted(runs)
    ev = np.array([np.asarray(runs[s]['eval_returns'], float) for s in ss])
    auc = ev.mean(1)
    lo, hi = boot(auc)
    common = [s for s in ss if s in base]
    d = np.array([np.mean(runs[s]['eval_returns']) - np.mean(base[s]['eval_returns']) for s in common])
    if len(common) and np.any(d != 0):
        dlo, dhi = boot(d)
        delta = f'{d.mean():+.1f} [{dlo:+.1f}, {dhi:+.1f}], p={wilcoxon(d).pvalue:.3f}'
    else:
        delta = '±0' if len(common) else '–'
    solved = int((ev.max(1) > 0).sum())
    cov = np.mean([runs[s]['node_counts'][-1] / n_nodes(runs[s]) for s in ss]) * 100
    phase = [ev[:, a:b].mean() for a, b in ((0, 25), (25, 50), (50, ev.shape[1]))]
    return (f'{len(ss)} | {auc.mean():.1f} [{lo:.1f}, {hi:.1f}] | {delta} | {solved}/{len(ss)} | {cov:.0f} % | '
            + ' / '.join(f'{p:.1f}' for p in phase))


def main():
    print('# One bug fix at a time (NYC, seeds 0-19, authors\' code otherwise; same machine and env)\n')
    print('Change = configuration minus the authors\' code on the same seed (paired by task), 95 % bootstrap CI, '
          'Wilcoxon p. Phases: epochs 0-24 (before any option), 25-49, 50-124.\n')
    for m in ('sp', 'neo1', 'neo', 'qlnov'):
        base = load(AUTHORS, m)
        rows = [(label, load(folder, m)) for label, folder in FOLDERS]
        rows = [(label, runs) for label, runs in rows if runs]
        if len(rows) < 2:
            continue
        paper = f' (paper AUC {PAPER[m]})' if m in PAPER else ''
        print(f'## {NAME[m]}{paper}\n')
        print('| configuration | n | AUC [95% CI] | change vs authors\' code | seeds ever solved | final coverage | AUC by phase |')
        print('|---|---|---|---|---|---|---|')
        for label, runs in rows:
            print(f'| {label} | {summary(runs, base)} |')
        print()

    print('## Q-learning-novelty: the paper\'s two novelty bonuses (authors\' code otherwise)\n')
    print('| bonus | n | AUC [95% CI] | change vs code\'s bonus | seeds ever solved | final coverage | AUC by phase |')
    print('|---|---|---|---|---|---|---|')
    base = load(AUTHORS, 'qlnov')
    for label, folder in (('0.01/sqrt(n(s,a)): main text and code', AUTHORS),
                          ('0.01/sqrt(N(s)): appendix, current state', os.path.join('results', 'ablation', 'fix-none_qlbonus-state')),
                          ('0.01/sqrt(N(s\')+1): appendix, next state', os.path.join('results', 'ablation', 'fix-none_qlbonus-next_state')),
                          ('0.01/sqrt(n(s,a)), optimistic start Q = 0.01/(1-gamma) = 1 (not in the paper)',
                           os.path.join('results', 'ablation', 'fix-none_qlinit-optimistic'))):
        runs = load(folder, 'qlnov')
        if runs:
            print(f'| {label} | {summary(runs, base)} |')
    print(f'\nPaper (Fig. 3k): AUC {PAPER["qlnov"]}.\n')

    print('## NEO minus NEO (first ev.) under the fixes (C3)\n')
    print('Seeds 0-19 for every configuration; seeds 0-99 where both variants ran on all 100 tasks '
          '(authors\' code: run_authors_env.sh; corrected code: CODE=fixed run_authors_env.sh).\n')
    print('| configuration | tasks | NEO | NEO (first ev.) | NEO minus NEO (first ev.) [95% CI] | NEO better | Wilcoxon p |')
    print('|---|---|---|---|---|---|---|')
    rows = [(label, folder, SEEDS) for label, folder in FOLDERS]
    rows += [(label, folder, range(100)) for label, folder in FOLDERS if label in ('authors\' code (no fix)', 'all fixes')]
    for label, folder, seeds in rows:
        neo, neo1 = load(folder, 'neo', seeds), load(folder, 'neo1', seeds)
        common = sorted(set(neo) & set(neo1))
        if len(common) < 2 or (len(seeds) > len(SEEDS) and len(common) < len(seeds)):
            continue
        a = np.array([np.mean(neo[s]['eval_returns']) for s in common])
        b = np.array([np.mean(neo1[s]['eval_returns']) for s in common])
        lo, hi = boot(a - b)
        print(f'| {label} | {common[0]}-{common[-1]} | {a.mean():.1f} | {b.mean():.1f} | {(a - b).mean():+.1f} [{lo:+.1f}, {hi:+.1f}] | '
              f'{int((a > b).sum())}/{len(common)} | {wilcoxon(a - b).pvalue:.3f} |')
    print()

    print('## Eigen-options (authors\' code, run_nyc.py --method eigen)\n')
    print('Started together after the batch; wall clock from logs/authors_env/run_eigen.log (copy of the server\'s). '
          'The run logs are block-buffered, so "last logged step" lags behind a running job.\n')
    print('| seed | outcome | wall clock |')
    print('|---|---|---|')
    start, ends = None, {}
    queue_log = os.path.join('logs', 'authors_env', 'run_eigen.log')
    if os.path.exists(queue_log):
        day, last = 0, None  # the log has times of day only; lines are in time order, so a smaller time is the next day
        for line in open(queue_log):
            m = re.match(r'(\d\d):(\d\d):(\d\d) (.*)', line)
            if not m:
                continue
            t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            if last is not None and t < last:
                day += 1
            last = t
            t += day * 86400
            if 'starting eigen-options' in m[4]:
                start = t
            elif e := re.match(r'(done|FAILED) eigen (\d+)', m[4]):
                ends[int(e[2])] = t - start if start is not None else None
    for log in sorted(glob.glob(os.path.join('logs', 'authors_env', 'eigen_seed*.log')),
                      key=lambda p: int(re.search(r'seed(\d+)', p).group(1))):
        s = int(re.search(r'seed(\d+)', log).group(1))
        txt = open(log, errors='replace').read()
        steps = re.findall(r'step_count:\s+(\d+)', txt)
        pkl = os.path.join(AUTHORS, f'nyc_eigen_k4_seed{s}.pkl')
        wall = f'{ends[s] / 3600:.1f} h' if ends.get(s) is not None else '–'
        if os.path.exists(pkl):
            with open(pkl, 'rb') as fh:
                r = pickle.load(fh)
            out = (f'finished, AUC {np.mean(r["eval_returns"]):.1f}, goal reached in evaluation: '
                   f'{"yes" if max(r["eval_returns"]) > 0 else "no"}, '
                   f'final coverage {r["node_counts"][-1] / len(r["visitation"]) * 100:.0f} %')
        elif arpack := re.search(r'ArpackNoConvergence: .*?\((\d+) iterations, (\d+)/(\d+) eigenvectors converged\)', txt):
            update = (int(steps[-1]) // 50000 + 1) * 50000 if steps else None  # logged every 2k steps, updates every 50k
            out = (f'ArpackNoConvergence: {arpack[2]}/{arpack[3]} eigenvectors converged after {int(arpack[1]):,} '
                   f'iterations (SciPy\'s cap, 10 × nodes)' + (f', at the option update at step {update:,}' if update else ''))
        elif (err := re.findall(r'\w+Error[^\n]*', txt)):
            out = err[-1][:120]
        else:
            out = 'still running when this was written' + (f' (last logged step {int(steps[-1]):,})' if steps else ' (nothing logged yet)')
        print(f'| {s} | {out} | {wall} |')


if __name__ == '__main__':
    main()
