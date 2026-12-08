# C3 on NYC: the authors' code rerun in an author-matched environment

*8 Dec 2026. Seeds 0–19 are complete. Seeds 20–99 for NEO and NEO (first ev.) are running on the same server; this file will be updated when they finish.*

## Why we reran

Two runs of the authors' code on the same 20 NYC tasks disagreed on C3 ("several eigenvectors beat one"):

- On Yilin's laptop, NEO beat NEO (first ev.) by +6.7 AUC points.
- On Céline's PSI cluster, NEO (first ev.) was ahead by 4.4 points.

SP-novelty and Q-learning-novelty matched between the two. We reran everything in a third environment built to match the authors' reported package versions. The goal was to see which run, if any, is closer to the authors' setup, and whether the software environment explains the gap.

## Setup

| | laptop (`results/nyc`) | PSI (Céline) | server (`results/authors_env`) |
|---|---|---|---|
| OS / CPU | macOS, arm64 | Linux x86_64, PSI Tier-3 | Linux x86_64 (Ubuntu 22.04), AMD EPYC 7702 |
| Python / numpy / scipy | 3.12.7 / 2.5.4 / 1.18.1 | 3.11.17 / 2.4.6 / 1.17.1 | 3.11.9 / 1.26.4 / 1.15.3 |
| BLAS | Accelerate | not recorded | OpenBLAS (pip wheels) |
| threads per run | not set | 1 (`run_fix_comparison.sh`) | 1 |

- **Server env `neo-authors`** ([requirements_authors_env.txt](../../requirements_authors_env.txt)):
  - Matches the authors' reported versions: Python 3.11.9, numpy 1.26.4, networkx 3.3, pandas 2.2.3, osmnx 2.0.3, geopandas 1.0.1, shapely 2.1.1, pyproj 3.7.1, pyogrio 0.11.0.
  - scipy and BLAS are guesses, because the authors do not report them. scipy 1.15.3 was the latest release when they installed osmnx (May 2025).
- **Code:** commit `c182c32`, `run_nyc.py`, frozen graph `data/nyc`, seeds 0–19, all four methods.
- **Commands:**
  - `./run_authors_env.sh "neo neo1 sp qlnov" 0 19` runs the experiments.
  - `python compare_envs.py` compares them and writes [authors_env_output.txt](authors_env_output.txt) and the per-seed AUCs in [authors_env_per_seed.csv](authors_env_per_seed.csv).

## Results (seeds 0–19)

**1. The tasks are identical.** SP-novelty and Q-learning-novelty are bit-identical between the laptop and the server for all 20 seeds. That covers the full evaluation curve and the node counts. Graph, seeding, start/goal pairs and environment dynamics are therefore the same on both machines.

**2. Every NEO run differs, and it starts at the first option update.** No NEO or NEO (first ev.) run is identical (0/20 each).

- For every seed, the first 50k steps match step for step.
- At the first option update, the eigenvalues ARPACK returns differ by 6e-16 to 8e-14, which is rounding error.
- That is enough to change the options. The number of visited nodes splits from epoch 26 on (median; range 26–64), and the evaluation curves split later.
- Per seed, a run's AUC moves by 13.2 points on average for NEO and 17.0 for NEO (first ev.).
- The same seed on the two machines correlates with r = 0.70 (NEO) and 0.51 (NEO (first ev.)). Roughly half of a run's outcome is the task; the rest is chaotic.

**3. The server agrees with PSI, not with the laptop.**

| AUC, authors' code, seeds 0–19 | laptop | PSI | server |
|---|---|---|---|
| NEO | 52.2 | 54.4 | 50.5 [40.0, 61.2] |
| NEO (first ev.) | 45.5 | 58.8 | 57.6 [49.5, 65.7] |
| SP-novelty | 1.8 | 1.8 | 1.8 |
| Q-learning-novelty | 0.0 | 0.0 | 0.0 |

- The laptop's NEO (first ev.) is the outlier. On the same seeds it is 12.1 points below the server, Wilcoxon p = 0.015, which stays below 0.05 after correcting for the two NEO variants.
- NEO itself does not shift: −1.7 points, p = 0.58.
- With three machines we cannot tell whether arm64/Accelerate pushes NEO (first ev.) down, or whether the laptop drew an unlucky set of runs.

**4. C3: pooled over machines, NEO and NEO (first ev.) are level.**

| NEO − NEO (first ev.), paired by seed | n | difference [95% CI] | NEO better | Wilcoxon p |
|---|---|---|---|---|
| laptop | 20 | +6.7 [−3.4, +17.8] | 11/20 | 0.33 |
| server | 20 | −7.2 [−14.0, −0.8] | 6/20 | 0.06 |
| PSI (means only) | 20 | −4.4 | – | – |
| laptop + server, mean of the two runs per seed | 20 | **−0.2 [−7.4, +7.2]** | 9/20 | 0.84 |

## What this means

- **C3 is not supported on NYC.**
  - The paper does not plot NEO (first ev.) for NYC. It claims the benefit of several eigenvectors from its other domains.
  - On NYC, averaged over machines, four eigenvectors per update do no better than one.
  - The earlier "+6.7" and "−4.4" are two noisy draws of the same quantity, not a contradiction.
- **The machine acts as part of the random seed for NEO.** A 20-seed mean of a NEO variant can move by several points from one machine to another. Every NEO number in the report carries this extra noise. NEO's C2 result is not affected: 52.2, 54.4 and 50.5 are all far above the baselines and consistent with each other.
- **Bit-exact reproduction of the authors' NEO runs is out of reach.** Even with their package versions, the results depend on BLAS and CPU, and the authors do not report those. A reproducible NEO result has to be stated as a distribution over seeds and machines.

## Open

- Seeds 20–99, NEO and NEO (first ev.), server: running (`./run_authors_env.sh "neo neo1" 20 99`). This gives a paired C3 estimate on 100 tasks from one machine.
- Céline's per-seed PSI files would add a third run per task. Only the means are in the repo (`plots_fix_comparison/summary.md`).
- Limits:
  - scipy 1.15.3 and OpenBLAS are guesses.
  - The laptop's thread count was not set.
  - Each machine ran every seed once.
  - Only NYC was tested.
