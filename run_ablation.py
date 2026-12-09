# One (fixes, method, seed) run on the frozen NYC graph with neo_ablation.py: any subset of the bug fixes B1-B6,
# and Q-learning-novelty with either of the paper's two novelty bonuses.
# Seeding, graph and saved fields are as in run_fix_comparison.py.
#
# python run_ablation.py --fixes B1 --method sp --seed 0                   # only B1 fixed
# python run_ablation.py --fixes all-B4 --method neo1 --seed 0             # every fix except B4
# python run_ablation.py --fixes none --method qlnov --ql-bonus state --seed 0   # authors' code, appendix bonus
# python run_ablation.py --fixes B3dead --method neo1 --seed 0             # B3 for dead ends only (goal uncounted)
# python run_ablation.py --fixes none --method qlnov --ql-init optimistic --seed 0   # optimistic initial Q-values
# Results: <out>/fix-<tag>[_qlbonus-<bonus>][_qlinit-<init>]/nyc_<method>_k<k>_seed<s>.pkl
import os
import time
import random
import pickle
import argparse
import numpy as np
from run_nyc import METHODS
from neo_ablation import parse_fixes, fixes_tag, QL_BONUSES, QL_INITS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fixes', required=True, help="none | all | all-B4 | B1 | B1,B3 | B3dead ...")
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--ql-bonus', choices=QL_BONUSES, default='sa', help='Q-learning-novelty bonus (default: as published)')
    p.add_argument('--ql-init', choices=QL_INITS, default='zero', help='initial Q-values of the primitive actions (default: as published)')
    p.add_argument('--graph', default='nyc', help='folder in data/ written by nyc_graph.py')
    p.add_argument('--out', default=os.path.join('results', 'ablation'))
    a = p.parse_args()

    fixes = parse_fixes(a.fixes)
    option_name, num_options = METHODS[a.method]
    np.random.seed(a.seed)  # as run_nyc.py (DEVIATIONS.md D5)
    random.seed(a.seed)

    from nyc_graph import load_graph
    from neo_ablation import run_training_on_env_ablation
    G = load_graph(a.graph)
    t0 = time.time()
    training, evals, nodes, edges, _agent, visitation, info = run_training_on_env_ablation(
        G, 'street', option_name=option_name, num_options=num_options, option_eps=0.1, det_option_policy=True,
        reward_eval=True, RW_LAP=True, seeds=[a.seed], fixes=fixes, ql_bonus=a.ql_bonus, ql_init=a.ql_init)
    wall = time.time() - t0

    config = ('fix-' + fixes_tag(fixes) + ('' if a.ql_bonus == 'sa' else f'_qlbonus-{a.ql_bonus}')
              + ('' if a.ql_init == 'zero' else f'_qlinit-{a.ql_init}'))
    out_dir = os.path.join(a.out, config)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'{a.graph}_{a.method}_k{num_options}_seed{a.seed}.pkl')
    with open(out, 'wb') as f:
        pickle.dump({
            'fixes': sorted(fixes), 'ql_bonus': a.ql_bonus, 'ql_init': a.ql_init, 'method': a.method, 'option_name': option_name,
            'num_options': num_options, 'seed': a.seed, 'graph': a.graph, 'eval_interval': 2000,
            'n_nodes': G.number_of_nodes(), 'eval_returns': evals[0], 'node_counts': nodes[0],
            'edge_counts': edges[0], 'training_returns': training[0], 'visitation': visitation, 'info': info[0],
            'wall_clock_s': wall,
        }, f)
    print(f'saved {out} ({wall / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
