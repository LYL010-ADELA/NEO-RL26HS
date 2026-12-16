# Run variants: which code, which software, which results

Our results differ along two independent axes:

1. **Code version**: what the agent does. The authors' code with its bugs, our corrected version, or the authors' code with the paper's settings.
2. **Software environment**: which package versions ran the code. This changes nothing in the method, but NEO's numbers vary between environments (see below).

Every result set is one code version run in one environment, listed in section 4.

## 1. Code versions

| Name | Code | What it does | Bugs (DEVIATIONS.md) |
|---|---|---|---|
| **As published** | `all_functions.py` + `run_training_on_env` in `Many_Streets_Eval.py` | exactly what the authors ran (only the indentation fix D1) | all of B1–B12 kept |
| **Corrected** | `neo_fixes.py` (`run_training_on_env_fixed`) | as published, with the bugs B1–B6 fixed; all settings as in the authors' code | B1–B6 fixed |
| **As published + paper settings** | `paper_settings.py` (`run_training_on_env_paper_settings`) | as published, bugs included, but every setting the paper states and the code sets differently is set as in the paper (S1–S4). Aim: reproduce the paper's figures as closely as possible | all kept |

The settings S1–S4 that "as published + paper settings" changes:
- **S1:** evaluation with ε = 0, as the paper states, instead of 0.1.
- **S2:** a random option only on ε-exploration steps (probability 0.01 per step), not at every step (0.1).
- **S3:** options start at Q = −0.00001, not −0.001.
- **S4:** random goal and start = farthest state from it, instead of random start and goal = farthest from it. This removes the trivial tasks of D16.

Corrected and "as published + paper settings" change different things: the first fixes bugs and keeps the code's settings, the second keeps the bugs and uses the paper's settings.

How to run each version:

| | As published | Corrected | As published + paper settings |
|---|---|---|---|
| NYC, one run | `run_nyc.py` or `run_fix_comparison.py --version original` | `run_fix_comparison.py --version fixed` | `run_fix_comparison.py --version paper_settings` |
| 7 cities | `Many_Streets_Eval.py` | `Many_Streets_Eval.py --fixed` (`FIXED=1` in `run_many_streets.sh`); longer runs with `--epochs N` (`EPOCHS=N`, at most 425, DEVIATIONS.md D17) | `Many_Streets_Eval.py --paper-settings` (`PAPER_SETTINGS=1` in `run_many_streets.sh`) |
| Plots, 7 cities | `viz_many_streets.py`, `plots_many_streets.py` → `plots_many_streets/` | the same with `--fixed` (and `--epochs N` in `viz_many_streets.py`) → `plots_many_streets_fixed/` | the same with `--paper-settings` → `plots_many_streets_paper_settings/` |

## 2. Software environments

| Name | Where | Versions |
|---|---|---|
| **Laptop** | Yilin's laptop (macOS, Apple M4 Pro, arm64, Accelerate) | `requirements.txt`: Python 3.12.7, numpy 2.5.4, scipy 1.18.1, networkx 3.7 |
| **Server, env `neo-authors`** | Yilin's server (Linux x86_64, AMD EPYC 7702, Zen 2; OpenBLAS from the pip wheels: numpy 0.3.23, scipy 0.3.28) | the authors' reported versions, `requirements_authors_env.txt`: Python 3.11.9, numpy 1.26.4, scipy 1.15.3, networkx 3.3 |
| **Old env `neo`** | PSI Tier-3 (Linux x86_64, OpenBLAS), conda env `/work/cewallar/miniconda3/envs/neo`. `fix_comparison_env_neo/` ran on two CPU types: 72 of its 160 runs on nodes t3wn72/73 (AMD EPYC 7702P, Zen 2), the rest on EPYC 7763 nodes (Zen 3) | Python 3.11.17, numpy 2.4.6, scipy 1.17.1, networkx 3.6.1 |
| **New env `neo312`** | PSI Tier-3 (Linux x86_64), conda env `/work/cewallar/miniconda3/envs/neo312`. Set 4 ran entirely on nodes t3wn80–91: AMD EPYC 7763 (Zen 3, family 25 model 1, AVX2/FMA, no AVX-512; Slurm labels them AMD_EPYC_7713). OpenBLAS from the pip wheels: numpy 0.3.34, scipy 0.3.31 | exactly `requirements.txt` (same versions as the laptop) |

`run_many_streets.sh` and `run_fix_comparison.sh` use `neo` by default; `neo312` is selected with `CONDA_ENV=neo312`.

**Why the environment matters (D4).** NEO and NEO (first ev.) compute eigenvectors with ARPACK. Tiny rounding differences, from the package versions *and* from the machine (CPU, maths library), change the options, and the runs then diverge.
- **SP-novelty and Q-learning-novelty** use no eigenvectors. They give bit-identical results in every environment.
- **NEO and NEO (first ev.)** never match across machines, not even between the laptop and `neo312`, which have the same package versions but a different CPU and maths library. The runs split from about epoch 26 on, and per task the AUC moves by 13–22 points. The 20-task means agree within seed noise: on NYC, NEO's AUC was 52.2 (laptop), 50.5 (server), 54.4 (`neo`) and 49.2 (`neo312`). Details: `analysis/nyc/C3_AUTHORS_ENV.md`, `analysis/nyc/RUN_COMPARISON.md`.

## 3. Graphs

| Graph | Used by | Edges |
|---|---|---|
| **Frozen NYC** (`data/nyc/`, `nyc_graph.py`) | all NYC runs: `run_nyc.py`, fix comparison | 22,322 |
| **Many-cities graphs** (osmnx download cache, built in `Many_Streets_Eval.py`) | the 7-city runs | NYC: 22,318 |

The two NYC graphs are not the same set of 10,000 intersections, so "seed k" is a different task in each (D11). The paper's graph has 22,354 edges; it cannot be recovered.

## 4. All result sets

Results are on `/work/cewallar/PhD_UZH/Reinforcement_Learning_NEO/` unless stated otherwise.

| # | Experiment | Code | Env | Results | Figures | Status |
|---|---|---|---|---|---|---|
| 1 | NYC, C2/C3 (Yilin) | as published | laptop | `results/nyc/` on Yilin's laptop | `analysis/nyc/` | done |
| 2 | 7 cities | as published | old `neo` | `many_streets_results_env_neo/` (1, 5 and 20 seeds) | `plots_many_streets/` (*) | done |
| 3 | 7 cities | as published + paper settings | new `neo312` | `many_streets_results/` (files `*_papersettings.pkl`; 1 and 20 seeds) | `plots_many_streets_paper_settings/` | done |
| 4 | NYC fix comparison | as published, corrected, as published + paper settings | new `neo312` | `fix_comparison/{original,fixed,paper_settings}/`; copy in the repo: `results_psi/fix_comparison/` | `plots_fix_comparison/` | done |
| 5 | NYC rerun (Yilin) | as published, corrected | server | `results/authors_env/`, `results/fix_comparison/fixed/` on Yilin's server; seeds 0–19, NEO variants 0–99 | `analysis/nyc/C3_AUTHORS_ENV.md`, `RUN_COMPARISON.md` | done |
| 6 | NYC ablation, one bug fix at a time (Yilin) | `neo_ablation.py` | server | `results/ablation/` on Yilin's server; seeds 0–19 | `analysis/nyc/ABLATION.md` | done (eigen-options partly) |
| 7 | 7 cities | corrected | new `neo312` | `many_streets_results/` (files `*_seeds20_fixed.pkl`: 125 epochs; `*_seeds20_fixed_epochs{200,300,400}.pkl`: longer runs, D17); 20 seeds | `plots_many_streets_fixed/seeds/` (`*_seeds20.pdf`; `*_epochs<N>.pdf` with a dashed line at epoch 125) | done |

Every NYC run of sets 1, 4, 5 and 6, plus the old `fix_comparison_env_neo/`, is listed with its AUC, final coverage and "goal reached" in `analysis/nyc/all_runs_per_seed.csv` (`python export_per_seed.py`; each machine adds its own runs and keeps the others' rows).

(*) To regenerate these figures, point the scripts to that folder: `NEO_RESULTS_DIR=/work/.../many_streets_results_env_neo python viz_many_streets.py`.

Old or cancelled result sets, not to be used:

| Folder | What | Why not |
|---|---|---|
| `fix_comparison_env_neo/` | fix comparison (as published + corrected) in old `neo` | replaced by set 4; its corrected runs still had an evaluation leak (B4), fixed on 8 Dec |
| `cancelled_as_published_neo312/` | 7 cities, as published, `neo312`, partial | cancelled |
| `cancelled_paper_mode/` | an earlier variant "corrected + paper settings", partial | cancelled, replaced by "as published + paper settings" |

## 5. Which set for which part of the report

Everything compared with the paper uses **as published + paper settings**:
- the poster's C2 figure already does;
- it removes the trivial tasks of D16;
- its evaluation is greedy (ε = 0), so a 100 means the goal was found;
- it ran in the `requirements.txt` environment.

The as-published runs go to the appendix, to show that the conclusions do not depend on this choice. Every caption names the code version ("authors' code with the paper's stated settings, S1–S4").

| Report part | Main result set | Appendix / optional |
|---|---|---|
| C2, NYC reproduction | 4 `paper_settings` (`poster_fig_c2.py`: the paper's Fig. 3k next to ours) | 1, 4 `original` and 5: the authors' code as published, on three machines (NEO 49–54 everywhere) |
| Bugs in the authors' code | 4: all three versions (`plots_fix_comparison/`); 6 for the effect of each bug alone | 5: corrected code on 100 tasks |
| C3, one vs several eigenvectors | NYC: the per-machine table of seeds 0–19 (sets 1, 4, 5; authors' and corrected code; `analysis/nyc/RUN_COMPARISON.md` §1), because a single machine's 20 tasks can show either sign. Not the paper-settings runs: they keep the bugs | 5: 100 tasks on one machine; cities: 2, 3 and 7 |
| Extension, other cities | 3 (`plots_many_streets_paper_settings/`) | 2 (`plots_many_streets/`, as published); 7 (`plots_many_streets_fixed/`, corrected code, 125 epochs and longer) |

Figures per section: `REPORT_OUTLINE.md`.

## 6. What the three code versions give (20 seeds, `neo312`)

NYC, frozen graph (set 4, `plots_fix_comparison/summary.md`). AUC = mean evaluation return over training.

| Method | As published | Corrected | As published + paper settings | Paper (Fig. 3k, digitized) |
|---|---|---|---|---|
| NEO, AUC | 49.2 | 48.1 | 56.8 | 64.1 |
| NEO (first ev.), AUC | 48.8 | 35.6 | 63.3 | not shown |
| SP-novelty, AUC | 1.8 | 11.6 | 1.8 | 11.4 |
| Q-learning-novelty, AUC | 0.0 | 0.0 | 0.0 | 20.1 |
| NEO, final coverage | 86 % | 88 % | 77 % | – |

7 cities, mean over cities (sets 2 and 3), as published → paper settings: NEO AUC 26 → 44 and coverage 81 → 66 %; NEO (first ev.) AUC 19 → 45 and coverage 78 → 64 %; SP-novelty AUC 2 → 2; Q-learning-novelty AUC 1.5 → 0.7.

7 cities, corrected code (set 7), mean over cities, 125 → 400 epochs: NEO AUC 22.0 → 60.0 and coverage 83 → 92 %; NEO (first ev.) AUC 18.3 → 56.7 and 80 → 90 %; SP-novelty AUC 4.9 → 9.4 and 51 → 66 %; Q-learning-novelty AUC 1.4 → 1.4 and 15 → 33 %.
- At 125 epochs NEO leads in every city, but in Paris only by 3 points (8.2 vs 5.0, and the 5.0 is the trivial seed of D16). NEO − NEO (first ev.) over all 140 tasks: +3.7 [−0.8, +8.1], Wilcoxon p = 0.04; NEO is higher in 6 of 7 cities. With the paper's settings (set 3) it was −1.8 [−5.5, +1.9], p = 0.21: as on NYC, fixing the bugs moves the comparison in favour of NEO, here only weakly.
- At 125 epochs most cities are far from converged. Over the last 20 of 400 epochs, NEO reaches the goal in 100 % of the evaluations in New York, Zurich, Cape Town and London, 90 % in Beijing, 81 % in New Delhi and 60 % in Paris; NEO (first ev.) 55–100 %, SP-novelty 5–35 %, Q-learning-novelty 0–5 %.
- NEO − NEO (first ev.), AUC over the whole run: +4.2 (p = 0.09) at 200, +7.7 (p = 0.004) at 300, +3.3 (p = 0.27) at 400 epochs. The baselines' runs are identical over the first 125 epochs in all four run lengths, NEO's are not (machine noise, section 2), so each run length is an independent replicate for NEO, and the spread of these numbers is mostly that noise.

In short:
- The paper's settings raise the evaluation return of both NEO variants: the evaluation has no random actions (S1), and the agent takes about 10 times fewer random options (S2).
- Coverage drops for every method. The start is now the state farthest from the goal (S4), usually at the edge of the city, and fewer random options also mean less exploration (S2).
- The baselines stay near 0 in all three versions. The paper's SP-novelty value is matched only by the corrected code, and the paper's Q-learning-novelty value by none.
