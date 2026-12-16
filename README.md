# [Re] Novel Exploration via Orthogonality

A reproduction of **NEO**: A. Theophilou and Ö. Şimşek, *Novel Exploration via Orthogonality*, NeurIPS 2025 ([OpenReview](https://openreview.net/forum?id=yJS1eZSNUv)).

- **Who:** Adrian Cazar Rubio, Nathan Cincera Brack, Yilin Lin and Céline Wallart.
- **Course:** Reinforcement Learning reproducibility project, University of Zurich, Fall 2026. Supervisor: Lucia Pezzetti.
- **Code base:** a fork of the authors' code, [AndreasTheo/NEO](https://github.com/AndreasTheo/NEO).
  - The authors' files are unchanged, except for one indentation fix that lets the code import ([DEVIATIONS.md](DEVIATIONS.md), D1).
  - Their original README is [README_authors.txt](README_authors.txt).

**In one sentence:** NEO's advantage on the New York street graph reproduces, but the paper's baseline scores and its statistics do not.

## Results at a glance

| Claim | Our verdict | Where to read more |
|---|---|---|
| **C1** · Theorem 3.3: from a frequently visited node, \|f\| increases along a path to a novel node | **Holds**, once the assumption f(v₀) ≠ 0 is added. Theorem 3.3 in the main text omits it (the appendix version, Theorem 8.1, has it); without it, the counterexample below breaks the statement. We re-derived the proof for any visit weights and for directed graphs. | the report, Section 3; [theory/counterexample_thm33.py](theory/counterexample_thm33.py) |
| **C2** · On NYC, NEO beats Q-learning-novelty and SP-novelty (Fig. 3k) | **Partially.** NEO's lead matches the paper: 44.0 in the paper, 47–55 in our runs. The baselines do not: Q-learning-novelty scores 0.0 (paper 20.1) and SP-novelty 1.8 (paper 11.4). | [analysis/nyc/COMPARISON_WITH_PAPER.md](analysis/nyc/COMPARISON_WITH_PAPER.md) |
| **C3** · Four eigenvectors beat one | **Inconclusive** with the authors' code: the sign changes with the machine. **Holds** once the bugs are fixed: +13.6 AUC over 100 tasks, p = 6·10⁻⁶. | [analysis/nyc/RUN_COMPARISON.md](analysis/nyc/RUN_COMPARISON.md), [C3_AUTHORS_ENV.md](analysis/nyc/C3_AUTHORS_ENV.md), [ABLATION.md](analysis/nyc/ABLATION.md) |
| **Extension** · 6 more cities (Zurich, Beijing, Cape Town, New Delhi, London, Paris) | With the paper's settings (our main set), both NEO variants lead both baselines in all seven cities, Paris included. With the authors' code as published (its own settings: ε = 0.1 in evaluation, random start, goal farthest from it), NEO leads everywhere except Paris, where every method fails. With the corrected code (125 epochs), NEO leads in every city too (in Paris only by 3 points), and NEO beats NEO (first ev.) in 6 of 7; trained for 400 instead of 125 epochs, both NEO variants reach the goal in 55–100 % of evaluations, the baselines in 0–35 %. | [plots_many_streets_paper_settings/](plots_many_streets_paper_settings/), [plots_many_streets/](plots_many_streets/), [plots_many_streets_fixed/](plots_many_streets_fixed/) |
| Eigen-options on NYC ("the solver would crash") | **Reproduced.** 4 of 5 seeds crash after 6–29 h. The crash is in ARPACK, not in the polar decomposition. | [analysis/nyc/ABLATION.md](analysis/nyc/ABLATION.md), §5 |
| Code review | 12 bugs in the authors' code (B1–B12); B1–B6 are fixed in `neo_fixes.py`. Our own 16 deviations from the original setup (D1–D16) are listed with their reasons. | [DEVIATIONS.md](DEVIATIONS.md), [README_corrections.md](README_corrections.md) |

**Results differ between machines.** NEO and NEO (first ev.) are not reproducible bit for bit across machines:
- Rounding in ARPACK changes the options, and from about epoch 26 on the runs diverge.
- SP-novelty and Q-learning-novelty use no eigenvectors and are identical everywhere.

We therefore report NEO per machine: a laptop, a server and the PSI cluster ([RUN_VARIANTS.md](RUN_VARIANTS.md), section 2).

## Where things are

| Part | Files |
|---|---|
| Plan and scope (October) | [REPRODUCTION_PLAN.md](REPRODUCTION_PLAN.md) |
| Every change from the paper or the code | [DEVIATIONS.md](DEVIATIONS.md): D1–D16 deviations, B1–B12 bugs |
| Which code version, environment and result set each number uses | [RUN_VARIANTS.md](RUN_VARIANTS.md) |
| C1 | the report, Section 3; [theory/](theory/) holds two numerical checks |
| C2 and C3 on NYC | [analysis/nyc/](analysis/nyc/): start with [COMPARISON_WITH_PAPER.md](analysis/nyc/COMPARISON_WITH_PAPER.md) and [RUN_COMPARISON.md](analysis/nyc/RUN_COMPARISON.md) |
| Bug fixes and their effect | [README_corrections.md](README_corrections.md), [plots_fix_comparison/](plots_fix_comparison/) |
| Effect of each bug fix alone; eigen-options | [analysis/nyc/ABLATION.md](analysis/nyc/ABLATION.md) |
| The paper's Fig. 3k, digitized | [paper/digitize_fig3k.py](paper/digitize_fig3k.py), [analysis/nyc/paper_fig3k.csv](analysis/nyc/paper_fig3k.csv) |
| Other cities | [plots_many_streets_paper_settings/](plots_many_streets_paper_settings/) (paper settings), [plots_many_streets/](plots_many_streets/) (as published), [plots_many_streets_fixed/](plots_many_streets_fixed/) (corrected code; also 200, 300 and 400 epochs, DEVIATIONS.md D17) |

## Three versions of the code

The authors' files stay as published, so that our reproduction runs what the authors ran. Two other versions sit next to them, each a separate module:

| Version | Code | What it does |
|---|---|---|
| **As published** | `all_functions.py`, `run_training_on_env` in `Many_Streets_Eval.py` | the authors' code, bugs included (only the indentation fix D1) |
| **Corrected** | [neo_fixes.py](neo_fixes.py) | the bugs B1–B6 fixed, all settings as in the authors' code |
| **As published + paper settings** | [paper_settings.py](paper_settings.py) | the bugs kept, but every setting the paper states and the code sets differently is set as in the paper (S1–S4); our main set for comparisons with the paper |

Bugs fixed in the corrected version (each with the original and corrected code, the evidence and its effect: [README_corrections.md](README_corrections.md)):
- **B1:** an option that is running when an episode ends no longer continues in the next episode.
- **B2:** SP-novelty: nodes that cannot reach the target get the worst distance (was 0, the target's own value).
- **B3:** the goal or dead end an episode ends in is counted as visited.
- **B4:** evaluation is greedy (ε = 0), as the paper states (was 0.1).
- **B5:** option value update: discount γ^τ (was γ^(τ+1)), no bootstrap from the goal.
- **B6:** reaching the goal does not start a new option.

Settings of "as published + paper settings" ([DEVIATIONS.md](DEVIATIONS.md), S1–S4):
- **S1:** evaluation with ε = 0.
- **S2:** a random option only on exploration steps (probability ε · 0.1 = 0.01), not at every decision.
- **S3:** options start at Q = −0.00001.
- **S4:** a random goal, with the start at the state farthest from it.

The three versions on NYC, 20 seeds: [plots_fix_comparison/](plots_fix_comparison/) (`run_fix_comparison.sh`, `plot_fix_comparison.py`). The seven cities: as published in [plots_many_streets/](plots_many_streets/), corrected in [plots_many_streets_fixed/](plots_many_streets_fixed/), paper settings in [plots_many_streets_paper_settings/](plots_many_streets_paper_settings/) (`run_many_streets.sh`, `viz_many_streets.py`). Which version, environment and machine each result set uses: [RUN_VARIANTS.md](RUN_VARIANTS.md).

## Data

- **The NYC graph:** [data/nyc/](data/nyc/) holds the graph frozen on 10 Nov 2026 (10,000 nodes, 22,322 edges; the paper's graph had 22,354).
  - The authors download the graph live from OpenStreetMap, so their exact graph cannot be recovered.
- **Every NYC run:** [analysis/nyc/all_runs_per_seed.csv](analysis/nyc/all_runs_per_seed.csv) has one row per run, 1,741 in all, over every machine and code version. Each row gives the AUC, final coverage, whether evaluation reached the goal, and the wall-clock time.
- **Raw results:** [results_psi/](results_psi/) has the raw result files of the PSI cluster's NYC runs. The laptop and server result files (about 150 MB) and the city runs (about 30 MB each) are not in the repository.

## Reproduce

Python 3.12. A single run uses one CPU core and up to about 5 GB of RAM.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions; the authors' versions: requirements_authors_env.txt

# one NYC run, 2-6 min; methods: neo, neo1 (first eigenvector), sp, qlnov, eigen (hours, often crashes)
python run_nyc.py --method neo --seed 0

# the same task with the corrected code, or with the authors' code under the paper's stated settings
python run_fix_comparison.py --version fixed --method neo --seed 0
python run_fix_comparison.py --version paper_settings --method neo --seed 0

python theory/counterexample_thm33.py    # C1 counterexample (numpy only)
python analyze_nyc.py                    # C2/C3 tables and curves from results/nyc
python compare_paper.py                  # our curves against the digitized Fig. 3k
python Many_Streets_Eval.py --instances 20 --paper-settings   # 7 cities
```

The batch scripts run all seeds:
- `run_authors_env.sh`: server, in an environment with the authors' package versions;
- `run_fix_comparison.sh` and `run_many_streets.sh`: the Slurm cluster;
- `run_ablation_batch.sh`: one bug fix at a time.

Each script explains its options in its header.
