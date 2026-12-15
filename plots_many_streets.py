# %%
import os
import sys
import pickle
import matplotlib
# when run as a plain script (no notebook), draw off-screen and save to file instead
INTERACTIVE = 'ipykernel' in sys.modules
if not INTERACTIVE:
    matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from scipy import stats
import chart_utils
from chart_utils import make_plots
# chart_utils turns on LaTeX text rendering; the tier3 LaTeX install lacks type1cm.sty, so use matplotlib's own renderer
matplotlib.rcParams['text.usetex'] = False
from Many_Streets_Eval import CITIES, METHODS, METHOD_COLORS, get_save_name


def t_conf_intervals(data, cumulative=False):
    # replaces chart_utils.compute_conf_intervals, which takes 1.96*std/sqrt(n) of a running average
    # (not of the plotted per-epoch mean) and so draws bands that are far too narrow.
    # here: half-width of the 95% t-interval of the mean over seeds, per epoch; 0 for a single seed
    out = []
    for runs in data:
        x = np.asarray(runs, dtype=float)
        n = x.shape[0]
        out.append(np.zeros(x.shape[1]) if n < 2 else stats.t.ppf(0.975, n - 1) * x.std(axis=0, ddof=1) / np.sqrt(n))
    return out

# python plots_many_streets.py                         -> all cities, single-seed results
# python plots_many_streets.py "New Delhi" --instances 20 -> only New Delhi, 20-seed results (mean + confidence band)
# python plots_many_streets.py --metric reward           -> evaluation return vs epoch, as in the paper
# python plots_many_streets.py --paper-settings --instances 20    -> the authors' code with the paper's settings, into plots_many_streets_paper_settings/
# python plots_many_streets.py --fixed --instances 20             -> the corrected code (neo_fixes.py), into plots_many_streets_fixed/
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('cities', nargs='*', default=list(CITIES))
parser.add_argument('--instances', type=int, default=1)
parser.add_argument('--metric', choices=['states', 'reward'], default='states', help='states discovered, or evaluation return')
parser.add_argument('--paper-settings', action='store_true', help="results of Many_Streets_Eval.py --paper-settings")
parser.add_argument('--fixed', action='store_true', help="results of Many_Streets_Eval.py --fixed")
args = parser.parse_args([] if INTERACTIVE else None)
cities_to_plot, instances, metric = args.cities, args.instances, args.metric

folder = 'per_city' + ('_reward' if metric == 'reward' else '') + ('' if instances == 1 else f'_seeds{instances}')
OUT_DIR = os.path.join('plots_many_streets_paper_settings' if args.paper_settings else 'plots_many_streets_fixed' if args.fixed else 'plots_many_streets', folder)
os.makedirs(OUT_DIR, exist_ok=True)
for city in cities_to_plot:
    print(f"City: {city}")
    option_names = []
    alg = []
    colors = []
    for method, (option_name, num_options, label) in METHODS.items():
        save_name = get_save_name(option_name, city, num_options=num_options, instances=instances, paper_settings=args.paper_settings, fixed=args.fixed)
        if not os.path.exists(save_name):
            print(f"  missing {save_name}, skipping")
            continue
        with open(save_name, "rb") as f:
            results = pickle.load(f)
        res = results['env_results'][(city, option_name)]
        print(f"  Method: {label}")
        n_states = len(res['final_agent'].G.nodes())
        print('  number of nodes: ', n_states)
        print('  number of edges: ', len(res['final_agent'].G.edges()))
        alg.append(res['node_instance_list:'] if metric == 'states' else res['eval_returns'])
        #alg.append(res['edge_instance_list'])
        option_names.append(label)
        colors.append([int(METHOD_COLORS[method][k:k + 2], 16) for k in (1, 3, 5)])
    if len(alg) == 0:
        continue
    plt.rcParams['figure.figsize'] = [6, 6]
    out_file = os.path.join(OUT_DIR, city.replace(' ', '_') + '.pdf')

    orig_show, orig_colors, orig_ci = chart_utils.pyplot.show, chart_utils.color_ls, chart_utils.compute_conf_intervals

    def finish_and_show(out_file=out_file):
        # chart_utils.plot() calls show() and then closes the figure, so fix the layout and save at show() time
        ax = plt.gca()
        ax.set_xlabel('Epoch (evaluation every 2000 training steps)')
        # the CI band can leave the possible range: return is 0 or 100 per evaluation, states are at most len(G)
        ax.set_ylim(-5, 105) if metric == 'reward' else ax.set_ylim(-0.04 * n_states, 1.04 * n_states)
        # chart_utils puts the legend lower left, on top of the curves -> move it below the plot
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=11)
        if INTERACTIVE:
            orig_show()
        else:
            plt.savefig(out_file, bbox_inches='tight')
    # temporary patches of chart_utils for this one plot (restored below, so re-running a notebook cell is safe)
    chart_utils.pyplot.show = finish_and_show
    chart_utils.color_ls = colors  # chart_utils colours series by position in color_ls -> paper colour per method
    chart_utils.compute_conf_intervals = t_conf_intervals
    try:
        make_plots(alg, option_names, plot_title=city + ' (Directed)', cumulative=False, episodic=False, track_disc_reward=False, open_plot=False, plot_y='States discovered' if metric == 'states' else 'Reward')
    finally:
        chart_utils.pyplot.show, chart_utils.color_ls, chart_utils.compute_conf_intervals = orig_show, orig_colors, orig_ci

# %%
