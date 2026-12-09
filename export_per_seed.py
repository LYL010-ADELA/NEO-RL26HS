# One row per run for every NYC result set on the laptop, the server and PSI (Céline), so the runs can be compared
# without the pkl files (results/ is git-ignored; the PSI env neo312 pkls are in the repo, results_psi/, the env neo ones on /work).
# Each machine only has its own pkls: rows of a set whose folder is not found here are kept from the existing CSV.
#
# python export_per_seed.py      writes analysis/nyc/all_runs_per_seed.csv
import os
import re
import csv
import glob
import pickle
import numpy as np

PSI = '/work/cewallar/PhD_UZH/Reinforcement_Learning_NEO'  # Céline's runs (RUN_VARIANTS.md): env neo312 = requirements.txt (copied to results_psi/), env neo = older versions
SETS = [  # (folder pattern, machine, code version)
    ('results/nyc', 'laptop', "authors' code"),
    ('results/authors_env', 'server', "authors' code"),
    ('results/fix_comparison/fixed', 'server', 'corrected code (neo_fixes.py, B4 as of 90766f5)'),
    ('results/ablation/*', 'server', 'ablation (neo_ablation.py)'),
    ('results/old_b4/fix_comparison/fixed', 'server', 'corrected code, B4 before 90766f5'),
    ('results/old_b4/ablation/*', 'server', 'ablation, B4 before 90766f5'),
    ('results_psi/fix_comparison/original', 'PSI neo312', "authors' code"),
    ('results_psi/fix_comparison/fixed', 'PSI neo312', 'corrected code (neo_fixes.py, B4 as of 90766f5)'),
    ('results_psi/fix_comparison/paper_settings', 'PSI neo312', "authors' code, paper settings (paper_settings.py)"),
    (PSI + '/fix_comparison_env_neo/original', 'PSI neo', "authors' code"),
    (PSI + '/fix_comparison_env_neo/fixed', 'PSI neo', 'corrected code, B4 before 90766f5'),
]
OUT = os.path.join('analysis', 'nyc', 'all_runs_per_seed.csv')
NAME = re.compile(r'nyc_(\w+?)_k(\d+)_seed(\d+)\.pkl$')


def main():
    old = list(csv.DictReader(open(OUT))) if os.path.exists(OUT) else []
    rows = []
    for pattern, machine, code in SETS:
        folders = sorted(glob.glob(pattern))
        if not folders:  # another machine's results: keep its rows
            rows += [dict(d, k=int(d['k']), seed=int(d['seed'])) for d in old if (d['machine'], d['code']) == (machine, code)]
            continue
        for folder in folders:
            config = os.path.basename(folder) if 'ablation' in pattern else ''
            for f in glob.glob(os.path.join(folder, '*.pkl')):
                m = NAME.search(f)
                if not m:
                    continue
                with open(f, 'rb') as fh:
                    r = pickle.load(fh)
                ev = np.asarray(r['eval_returns'], float)
                n = r.get('n_nodes') or len(r['visitation'])
                rows.append({'machine': machine, 'code': code, 'config': config, 'method': m.group(1),
                             'k': int(m.group(2)), 'seed': int(m.group(3)), 'auc': round(float(ev.mean()), 2),
                             'final_coverage_pct': round(100 * r['node_counts'][-1] / n, 2),
                             'goal_reached_in_eval': int(ev.max() > 0),
                             'wall_clock_s': round(r['wall_clock_s']) if r.get('wall_clock_s') else ''})
    rows.sort(key=lambda d: (d['machine'], d['code'], d['config'], d['method'], d['seed']))
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} runs written to {OUT}')


if __name__ == '__main__':
    main()
