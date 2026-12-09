# One (version, method, seed) run of the "authors' code vs corrected code" comparison on the frozen NYC graph.
# --version original: Many_Streets_Eval.run_training_on_env (the authors' loop, as in run_nyc.py)
# --version fixed:    neo_fixes.run_training_on_env_fixed (bugs B1-B6 of DEVIATIONS.md fixed)
# --version paper_settings: paper_settings.run_training_on_env_paper_settings (the authors' loop with the paper's settings, S1-S4)
# Seeding, graph and saved fields are the same as run_nyc.py, so all versions start from identical conditions
# (except paper_settings, which picks start and goal by the paper's rule, S4).
#
# python run_fix_comparison.py --version fixed --method sp --seed 0 --out /work/.../fix_comparison
import os
import sys
import time
import random
import pickle
import argparse
import numpy as np
from run_nyc import METHODS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--version', choices=['original', 'fixed', 'paper_settings'], required=True)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--graph', default='nyc', help='folder in data/ written by nyc_graph.py')
    p.add_argument('--out', default=os.path.join('results', 'fix_comparison'))
    a = p.parse_args()

    option_name, num_options = METHODS[a.method]
    np.random.seed(a.seed)  # as run_nyc.py (DEVIATIONS.md D5)
    random.seed(a.seed)

    from nyc_graph import load_graph
    G = load_graph(a.graph)
    t0 = time.time()
    if a.version in ('original', 'paper_settings'):
        if a.version == 'original':
            from Many_Streets_Eval import run_training_on_env
        else:
            from paper_settings import run_training_on_env_paper_settings as run_training_on_env
        training, evals, nodes, edges, _agent, visitation, info = run_training_on_env(
            G, 'street', option_name=option_name, num_options=num_options, directed=False,
            option_eps=0.1, det_option_policy=True, reward_eval=True, RW_LAP=True, seeds=[a.seed])
    else:
        from neo_fixes import run_training_on_env_fixed
        training, evals, nodes, edges, _agent, visitation, info = run_training_on_env_fixed(
            G, 'street', option_name=option_name, num_options=num_options,
            option_eps=0.1, det_option_policy=True, reward_eval=True, RW_LAP=True, seeds=[a.seed])
    wall = time.time() - t0

    out_dir = os.path.join(a.out, a.version)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'{a.graph}_{a.method}_k{num_options}_seed{a.seed}.pkl')
    with open(out, 'wb') as f:
        pickle.dump({
            'version': a.version, 'method': a.method, 'option_name': option_name, 'num_options': num_options,
            'seed': a.seed, 'graph': a.graph, 'eval_interval': 2000, 'n_nodes': G.number_of_nodes(),
            'eval_returns': evals[0], 'node_counts': nodes[0], 'edge_counts': edges[0],
            'training_returns': training[0], 'visitation': visitation, 'info': info[0], 'wall_clock_s': wall,
        }, f)
    print(f'saved {out} ({wall / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
