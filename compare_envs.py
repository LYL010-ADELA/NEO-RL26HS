# Same code, same NYC tasks, two machines: how much do the results of the authors' code change?
# Compares run_nyc.py results from two folders seed by seed (analysis/nyc/C3_AUTHORS_ENV.md).
#
# python compare_envs.py                                   # laptop (results/nyc) vs server (results/authors_env)
# python compare_envs.py --ref results/nyc --other results/authors_env --seeds 0-19
import os
import csv
import argparse
import pickle
import numpy as np
from scipy.stats import wilcoxon, pearsonr

K = {'neo': 4, 'neo1': 1, 'sp': 4, 'qlnov': 4}
NAME = {'neo': 'NEO', 'neo1': 'NEO (first ev.)', 'sp': 'SP-novelty', 'qlnov': 'Q-learning-novelty'}
# Céline's PSI runs of the authors' code, seeds 0-19 (plots_fix_comparison/summary.md); per-seed files not in the repo
PSI = {'neo': 54.4, 'neo1': 58.8, 'sp': 1.8, 'qlnov': 0.0}
RNG = np.random.default_rng(0)
N_BOOT = 10000


def load(folder, m, seeds):
    runs = {}
    for s in seeds:
        f = os.path.join(folder, f'nyc_{m}_k{K[m]}_seed{s}.pkl')
        if os.path.exists(f):
            with open(f, 'rb') as fh:
                runs[s] = pickle.load(fh)
    return runs


def auc(r):
    return float(np.mean(r['eval_returns']))


def boot_ci(x):
    x = np.asarray(x, float)
    i = RNG.integers(0, len(x), (N_BOOT, len(x)))
    return np.percentile(x[i].mean(1), [2.5, 97.5])


def first_diff(a, b):
    """First index where two sequences differ (None if equal over their common length)."""
    a, b = np.asarray(a), np.asarray(b)
    n = min(len(a), len(b))
    idx = np.nonzero(a[:n] != b[:n])[0]
    return int(idx[0]) if len(idx) else None


def first_eig_diff(ra, rb):
    """First option update whose eigenvalues differ, and the largest difference there."""
    for u, (ia, ib) in enumerate(zip(ra['info'], rb['info'])):
        ea, eb = np.asarray(ia[0]), np.asarray(ib[0])
        if ea.shape != eb.shape:
            return u, float('nan')
        if not np.array_equal(ea, eb):
            return u, float(np.max(np.abs(ea - eb)))
    return None, 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref', default=os.path.join('results', 'nyc'), help='first machine (laptop)')
    p.add_argument('--other', default=os.path.join('results', 'authors_env'), help='second machine (server)')
    p.add_argument('--seeds', default='0-19', help='seed range of the paired comparison, e.g. 0-19')
    p.add_argument('--csv', default=os.path.join('analysis', 'nyc', 'authors_env_per_seed.csv'))
    a = p.parse_args()
    lo_s, hi_s = map(int, a.seeds.split('-'))
    seeds = range(lo_s, hi_s + 1)
    R = {m: load(a.ref, m, seeds) for m in K}
    O = {m: load(a.other, m, seeds) for m in K}

    print(f'## Per method, seeds {a.seeds}: ref = {a.ref}, other = {a.other}\n')
    print('| method | n | ref AUC | other AUC [95% CI] | PSI AUC (means only) | runs identical | other - ref, per seed | Wilcoxon p | corr(ref, other) |')
    print('|---|---|---|---|---|---|---|---|---|')
    common = {}
    for m in K:
        ss = sorted(set(R[m]) & set(O[m]))
        common[m] = ss
        if not ss:
            continue
        x = np.array([auc(R[m][s]) for s in ss])
        y = np.array([auc(O[m][s]) for s in ss])
        same = sum(np.array_equal(R[m][s]['eval_returns'], O[m][s]['eval_returns'])
                   and np.array_equal(R[m][s]['node_counts'], O[m][s]['node_counts']) for s in ss)
        lo, hi = boot_ci(y)
        d = y - x
        pw = f'{wilcoxon(d).pvalue:.3f}' if np.any(d != 0) else '-'
        r = f'{pearsonr(x, y)[0]:.2f}' if np.std(x) > 0 and np.std(y) > 0 else '-'
        print(f'| {NAME[m]} | {len(ss)} | {x.mean():.1f} | {y.mean():.1f} [{lo:.1f}, {hi:.1f}] | {PSI[m]} | {same}/{len(ss)} '
              f'| {d.mean():+.1f} (mean abs {np.abs(d).mean():.1f}) | {pw} | {r} |')

    print('\n## Where the two machines part (NEO variants)\n')
    print('| method | seeds | first option update with different eigenvalues | max eigenvalue difference there | first epoch with different node counts (median, range) |')
    print('|---|---|---|---|---|')
    for m in ('neo', 'neo1'):
        ss = common[m]
        if not ss:
            continue
        ups, dmax, ep = [], [], []
        for s in ss:
            u, d = first_eig_diff(R[m][s], O[m][s])
            ups.append(u)
            dmax.append(d)
            e = first_diff(R[m][s]['node_counts'], O[m][s]['node_counts'])
            if e is not None:
                ep.append(e)
        ups_txt = ', '.join(f'update {u}: {ups.count(u)}' for u in sorted(set(ups), key=lambda v: (v is None, v)))
        ep_txt = f'{int(np.median(ep))} ({min(ep)}-{max(ep)})' if ep else 'none'
        print(f'| {NAME[m]} | {len(ss)} | {ups_txt} | {min(dmax):.0e} to {max(dmax):.0e} | {ep_txt} |')

    print('\n## NEO - NEO (first ev.), paired by seed\n')
    print('| runs | n | NEO | NEO (first ev.) | difference [95% CI] | NEO better | Wilcoxon p |')
    print('|---|---|---|---|---|---|---|')

    def row(label, neo, neo1):
        d = neo - neo1
        lo, hi = boot_ci(d)
        print(f'| {label} | {len(d)} | {neo.mean():.1f} | {neo1.mean():.1f} | {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] '
              f'| {int((d > 0).sum())}/{len(d)} | {wilcoxon(d).pvalue:.2f} |')

    ss = sorted(set(common['neo']) & set(common['neo1']))
    if ss:
        rn = np.array([auc(R['neo'][s]) for s in ss]); rn1 = np.array([auc(R['neo1'][s]) for s in ss])
        on = np.array([auc(O['neo'][s]) for s in ss]); on1 = np.array([auc(O['neo1'][s]) for s in ss])
        row('ref', rn, rn1)
        row('other', on, on1)
        row('both machines, mean of the two runs per seed', (rn + on) / 2, (rn1 + on1) / 2)
        print(f'| PSI (summary.md, means only) | 20 | {PSI["neo"]} | {PSI["neo1"]} | {PSI["neo"] - PSI["neo1"]:+.1f} | – | – |')
    # every seed the second machine has, also beyond the paired range
    allo = {m: load(a.other, m, range(0, 1000)) for m in ('neo', 'neo1')}
    so = sorted(set(allo['neo']) & set(allo['neo1']))
    if len(so) > len(ss):
        on_all = np.array([auc(allo['neo'][s]) for s in so])
        on1_all = np.array([auc(allo['neo1'][s]) for s in so])
        row(f'other, all seeds available ({so[0]}-{so[-1]})', on_all, on1_all)
        # every run we have: where a seed also ran on the first machine, average its two runs
        pn, pn1 = on_all.copy(), on1_all.copy()
        for i, s in enumerate(so):
            if s in R['neo'] and s in R['neo1']:
                pn[i] = (pn[i] + auc(R['neo'][s])) / 2
                pn1[i] = (pn1[i] + auc(R['neo1'][s])) / 2
        row(f'all runs ({so[0]}-{so[-1]}), mean of the available runs per seed', pn, pn1)
        both0 = [s for s, x, y in zip(so, on_all, on1_all) if x == 0 and y == 0]
        print(f'\nother, seeds {so[0]}-{so[-1]}: both NEO variants at AUC 0 on seeds {both0}; '
              f'sd of the per-seed difference {np.std(on_all - on1_all, ddof=1):.1f}')

    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    with open(a.csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'seed', 'auc_ref', 'auc_other', 'identical_run'])
        for m in K:
            for s in common[m]:
                w.writerow([m, s, f'{auc(R[m][s]):.2f}', f'{auc(O[m][s]):.2f}',
                            int(np.array_equal(R[m][s]['eval_returns'], O[m][s]['eval_returns'])
                                and np.array_equal(R[m][s]['node_counts'], O[m][s]['node_counts']))])
        for m in ('neo', 'neo1'):   # seeds only the second machine ran
            for s in sorted(set(allo[m]) - set(common[m])):
                w.writerow([m, s, '', f'{auc(allo[m][s]):.2f}', ''])
    print(f'\nper-seed AUC written to {a.csv}')


if __name__ == '__main__':
    main()
