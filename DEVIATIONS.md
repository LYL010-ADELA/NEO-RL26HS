# Deviations from the original setup

Every change relative to the authors' code (tag `upstream-original`, commit `bfa5aa1`) or to the paper's text, why we made it, and what it may change.
Scope so far: C2 / C3 (NYC) and the many-cities extension (D10–D15). Numbers refer to [REPRODUCTION_PLAN.md](REPRODUCTION_PLAN.md) §3.
Bugs we found in the authors' code are listed separately below (B1–B12). The as-published runs keep them; `neo_fixes.py` fixes B1–B6.

| # | What | Original | Ours | Why | Possible effect |
|---|---|---|---|---|---|
| D1 | Indentation fix in `all_functions.py:594` | TabError, module does not import | spaces | code did not run (§3.6) | none (whitespace) |
| D2 | Notebook → scripts | `NYC_Street_Evals.ipynb` | `Many_Streets_Eval.py` (Céline) + `run_nyc.py`; `run_training_on_env` logic unchanged, only a `seeds=` argument added | one process per (method, seed), parallel runs, saved results | none intended |
| D3 | Frozen graph | downloaded live from OSM on every run | downloaded once on 2026-11-10 with the same settings, stored in `data/nyc/` (`nyc_graph.py`) | OSM changes over time (§3.8) | our graph: 10,000 nodes / **22,322** edges vs. paper 10,000 / 22,354 (−0.14 % edges); not the authors' exact graph |
| D4 | Software versions | not reported | Python 3.12.7, numpy 2.5.4, scipy 1.18.1, networkx 3.7, osmnx 2.1.1 (`requirements.txt`) | no pins upstream | ARPACK / BFS order may differ from the authors'. The many-cities and fix-comparison runs (Céline, conda env `neo` on PSI Tier-3) used Python 3.11.17, numpy 2.4.6, scipy 1.17.1, networkx 3.6.1, osmnx 2.1.1. A rerun with the authors' versions (`requirements_authors_env.txt`, `run_authors_env.sh`) reproduces SP/QL bit for bit, but not NEO: its runs are chaotic in rounding error, see `analysis/nyc/C3_AUTHORS_ENV.md` |
| D5 | NumPy seeding | only `random.seed(run)` (start/goal) | additionally `np.random.seed(seed)` at process start | ε-greedy, option choice and env use NumPy; unseeded = not reproducible (§3.9) | none in expectation; makes runs repeatable |
| D6 | Number of runs | code default `instances=1` | 20 seeds (0–19) | paper reports 20 instances (§3.7) | — |
| D7 | Start/goal selection | paper: random goal, start = farthest from goal | **kept the code's rule**: random start, goal = farthest reachable node (hops) | the code produced Fig. 3k | the 20 seeds use only **3 distinct goals** (node 7367 for 13 seeds, 2181 for 4, 5024 for 3): seeds are not 20 independent tasks |
| D8 | Error band | paper text: "2σ error width"; code: `TWO_SIGMA = False`, so `chart_utils.compute_conf_intervals` draws 1.96·std/√n of a *running average* of the curve, not of the plotted per-evaluation mean (B10) | NYC: 95 % bootstrap CI of the mean, std reported in the table; many cities: 95 % t-interval of the mean over seeds | the original band is far too narrow; ±2σ would leave [0, 100] for a 0/100 return | presentation only |
| D9 | Saved results | (saving commented out) whole result dict incl. final agent | metrics only (eval returns, coverage, eigenvalues, visitation, wall clock) | each option deep-copies the agent's graph → very large files | none |
| D10 | More cities (Céline) | NYC only | 7 cities (`Many_Streets_Eval.py`, `CITIES`): NYC, Zurich, Beijing, Cape Town, New Delhi, London, Paris; radius per city = smallest 1 km step whose largest weakly connected drive component has ≥ 10,000 nodes (NYC keeps the paper's 7 km) | test whether C2 holds beyond one city | every city has exactly 10,000 nodes after the BFS sample, so `ep_time_horizon` and the 250k-step budget are the same everywhere |
| D11 | Many-cities graphs | — | built from the osmnx download cache of 26 Oct 2026, not frozen as CSV; NYC there has **22,318** edges vs. 22,322 in `data/nyc` | — | the many-cities NYC is *not* the same graph as the C2 runs: do not merge seed k of the two result sets |
| D12 | BFS sample (both pipelines, from the notebook) | `bfs_sample` starts at `next(iter(G))` | unchanged | kept as published | the 10,000-node sample is not centred on the requested point (0.2–1.4 km off; Cape Town 4.8 km, coastal) |
| D13 | Seeds in the many-cities runs | — | 20 seeds, NumPy + `random` seeded per seed exactly as `run_nyc.py` (D5), checked to repeat bit for bit | match C2 | older many-cities files (`*.pkl`, `*_seeds5.pkl`) are unseeded single draws: report the `_seeds20` results |
| D14 | NEO (first ev.) in the many-cities runs | — | `hotspot_options` with 1 option per update, as `neo1` in `run_nyc.py` | C3 on all cities | — |
| D15 | Many-cities result files | — | whole result dict incl. final agent (~30 MB each), stored on `/work` via `NEO_RESULTS_DIR` | home quota | none |
| D16 | Degenerate tasks (both pipelines, from the code's start/goal rule, see D7) | — | kept | kept as published | the goal is the farthest node *reachable* from a random start, so a start inside a small one-way pocket gives a trivial task: in the 20-seed many-cities runs, **New Delhi seed 18** (3 reachable nodes, goal 2 hops away) and **Paris seed 11** (4 nodes, 2 hops). There every method reaches the goal in every evaluation (return 100) and discovers ≤ 4 states (≈ 0 % coverage), for all 4 methods alike. The method ranking is unaffected, but those two cities' means shift: return +4 to +5 for every method; coverage by −1/20 of the method's mean (−4 for NEO and NEO (first ev.), −1.5 to −0.6 for SP-novelty and Q-learning-novelty). Without these seeds the mean return in **Paris** is 0.3 (NEO) and 0 (all others), and in New Delhi 0.5 (SP-novelty) and 0 (Q-learning-novelty): their ≈ 5 is entirely the trivial seed. Report with and without these seeds, or require the start to lie in the largest strongly connected component |

## Bugs in the authors' code

Found in a full code review (Dec 2026), checked against the paper. The as-published runs (C2, C3, many cities) keep all of them, so that they reproduce what the authors ran. `neo_fixes.py` fixes **B1–B6**; `run_fix_comparison.py` and `plot_fix_comparison.py` compare both versions on NYC.

| # | Where | What is wrong | Paper | Effect | Fixed in `neo_fixes.py` |
|---|---|---|---|---|---|
| B1 | `GraphWorld.reset_world` (`all_functions.py:146`), `AgentQ2.option_action` | an option that is running when an episode ends is never cleared, so it continues in the next episode; an option that leads into a dead end then runs in *every* later episode, and evaluation (a deep copy of the agent) inherits it | options end by β_o; an episode ends at the goal | **SP-novelty**: in a test run every training episode after the first option update and every evaluation started inside the same stuck option → its coverage freezes after 50k steps | yes: `active_option` cleared at every reset and at the start of evaluation |
| B2 | `AgentQ2.add_option`, SP-novelty (`all_functions.py:627`) | `defaultdict(int, lengths)`: nodes that cannot reach the target get distance 0 = the target's own value, so SP options climb into dead ends and sinks | "follows the shortest path distance to the most novel state" (Table 3) | handicaps SP-novelty, independently of B1 and B3 | yes: unreachable nodes get max distance + 1 |
| B3 | experiment loop (`run_training_on_env`, from the notebook) | the episode breaks at a goal or dead end *before* that state's visit count is incremented, so all dead ends stay at count 0 = "most novel" for the whole run (already noted in the 10 Nov meeting) | visit counts of states | SP-novelty keeps targeting dead ends; NEO's count term sees them as unvisited | yes: the final state is counted |
| B4 | `AgentQ2.take_prim_action` (`all_functions.py:503`), `evaluate_agent` | `act_randomly` is never switched off, so the "greedy" evaluation still takes random actions with ε = 0.1; `option_action(state, False)` only disables random option picks | "no exploration actions are taken (ε = 0)" (§6) | all evaluation returns (AUC, final return, "seeds solving") are ε = 0.1 rollouts; the same for all methods | yes: ε = 0 in evaluation; the greedy choice skips options that would end immediately (otherwise ε = 0 recurses forever) |
| B5 | `AgentQ2.option_termination` (`all_functions.py:482`) | option Q-update bootstraps with γ^(τ+1) instead of γ^τ, and also bootstraps from the terminal goal state | SMDP Q-learning | options undervalued by ~1 % | yes |
| B6 | `AgentQ2.option_termination` (`all_functions.py:485`) | after reaching the goal, `return self.option_action(state)` can start a new option at the goal, which then carries into the next episode (B1) | — | small; consumes random numbers | yes |
| B7 | `AgentQ2.__init__`, `add_option` (`all_functions.py:443`, 638–645) | `deque(maxlen=64)` drops the oldest option and shifts all indices, but the Q-table option columns are not shifted | — | none on the street graphs (≤ 16 options); affects small domains with many updates | no |
| B8 | `AgentQ2.option_action` (`all_functions.py:493`) | a random option is picked with probability 0.1 at *every* primitive decision, independent of ε | initP applies only on ε-exploration steps (≈ 0.01 per step) | 10× more option use than described; favours the option methods | no (design choice that produced Fig. 3) |
| B9 | `add_option`, eigen-options (`all_functions.py:614`) | uses v0, v1, −v1, v3: includes the trivial v0 and skips v2 | — | eigen-options only (not in C2/C3) | no |
| B10 | `chart_utils.compute_conf_intervals` | see D8: band of a running average, 1.96·std/√n, not 2σ | "2σ error width" | the paper's bands look far more precise than they are | not needed (our plots use their own CI) |
| B11 | `add_option`, cover options (`all_functions.py:599`) | combinatorial Laplacian (`normalized=False`) | normalized (Table 3) | cover options only | no |
| B12 | `add_option` | no λ < δ filter: the Z smallest Re λ are taken | Alg. 1 uses eigenvalues below δ | none on NYC (all 320 eigenvalues < 0.5) | no |

Also: `MEETING_2026-11-10.md` caveat 3 (pessimistic Q-learning-novelty bonus) is a design issue and is not changed in `neo_fixes.py`.

## Corrections to our NYC reports (C2/C3, Dec 2026 review)

- **"Greedy" evaluation** (`analysis/nyc/summary.md`, the meeting notes, `analyze_nyc.py` plot title): the evaluations use ε = 0.1 (B4), not ε = 0.
- **Wilcoxon tests**: one seed has a zero AUC difference, which scipy drops, so the effective n is 19, not 20, and scipy switches to the normal approximation. The exact p for 19 all-positive differences is 3.8e-6 (reported: 1.3e-4). The conclusion stands.
- **Theorem 3.2** (meeting notes): besides the row-stochastic assumption, a second hypothesis also fails in the seed-0 run: λ₁ = 0.4613 is *not* below the smallest non-zero count term (0.4534). "Exactly 0 on the sources" is ~1e-17 (round-off). That every never-visited node has no out-edge holds by construction.
- **Pre-registered statistic** (`REPRODUCTION_PLAN.md`, WP2): the CI of the paired AUC difference was not computed yet; only per-method CIs are.
- **`theory/check_frontier_zero.py`**: its greedy ascent follows edges of the agent's graph, while the real option moves along environment edges and stops at the global maximum, so it tests Thm 3.3 on `new_G`, not the option policy.

## Open questions (not yet decided)

- **SP-novelty options per update:** the NYC notebook uses 4 (four least-visited targets), `plots.ipynb` labels SP-novelty with 1. We use 4.
- **Novelty bonus:** main text and code use 0.01/√n(s,a); appendix Table 3 says β/√N(s). We use the code's version.
- **Option Q-initialisation:** paper −1e-5, code −0.001 for not-yet-updated options. We keep the code's.
