# All NYC runs side by side, and what the server runs added

*9 Dec 2026, Yilin. Written for Céline, to line up her PSI runs with the laptop and server runs. Details: [ABLATION.md](ABLATION.md), [C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md).*

## Status

- All server runs are finished, except eigen-options seeds 1, 2 and 4. They had been running for over 13 h at the time of writing.
- Every laptop and server run is in [all_runs_per_seed.csv](all_runs_per_seed.csv), one row per run (1,341 runs; `python export_per_seed.py`). Each row gives the AUC, final coverage, whether evaluation ever reached the goal, and the wall clock time.
- The pkl files themselves stay git-ignored (about 150 MB). Ask if you need them; they are on the server.

## 1. The same 20 tasks (seeds 0–19) on every machine

AUC = mean evaluation return over 125 epochs.

| | laptop | PSI, env `neo` | PSI, env `neo312` (your set 4) | server, env `neo-authors` |
|---|---|---|---|---|
| **authors' code** | | | | |
| NEO | 52.2 | 54.4 | 49.2 | 50.5 |
| NEO (first ev.) | 45.5 | 58.8 | 48.8 | 57.6 |
| NEO − NEO (first ev.) | +6.7 | −4.4 | +0.4 | −7.2 |
| SP-novelty | 1.8 | 1.8 | 1.8 | 1.8 |
| Q-learning-novelty | 0.0 | 0.0 | 0.0 | 0.0 |
| **corrected code** | | | | |
| NEO | – | 53.5 * | 48.1 | 48.4 |
| NEO (first ev.) | – | 36.6 * | 35.6 | 40.8 |
| NEO − NEO (first ev.) | – | +16.9 * | +12.5 | +7.6 |
| SP-novelty | – | 11.6 * | 11.6 | 11.6 |
| Q-learning-novelty | – | 0.0 * | 0.0 | 0.0 |

\* `fix_comparison_env_neo`, which RUN_VARIANTS.md marks as superseded because of the evaluation leak in B4.

Your third version, the authors' code with the paper's settings (`neo312`), gives NEO 56.8, NEO (first ev.) 63.3 (difference −6.5), SP-novelty 1.8 and Q-learning-novelty 0.0. Its start states differ (S4), so its tasks cannot be paired with the others.

## 2. Are our results the same?

- **SP-novelty and Q-learning-novelty: yes, in both code versions.** Your set 4 and the server agree to every digit both summaries show:

  | | your set 4 | server |
  |---|---|---|
  | SP-novelty, authors' code | AUC 1.8, coverage 50.2 %, 4 of 20 reach the goal | 1.84, 50.24 %, 4 |
  | SP-novelty, corrected code | AUC 11.6, coverage 59.8 %, 13 of 20 | 11.64, 59.78 %, 13 |
  | Q-learning-novelty, coverage | 22.8 % / 20.2 % | 22.84 % / 20.16 % |

  With the authors' code, laptop and server are bit-identical run for run (`check_identical.py`). With your pkls I could check the PSI runs bit for bit as well.
- **NEO and NEO (first ev.): no run matches across machines, and none can.**
  - ARPACK's eigenvalues differ by about 1e-14 at the first option update, and from epoch ~26 on the runs diverge ([C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md)).
  - So every machine is another random draw of the same 20 tasks. A paired per-task difference has an SD of about 24 points, so 20-task means can differ by several points.
  - Your numbers and mine are within that.
- **What every machine agrees on:**
  - The corrected code lowers NEO (first ev.) by 13–22 points and leaves NEO nearly unchanged:

    | corrected − authors' code | PSI `neo` | PSI `neo312` | server, 20 tasks | server, 100 tasks |
    |---|---|---|---|---|
    | NEO | −0.9 | −1.1 | −2.0 | +0.1 |
    | NEO (first ev.) | −22.2 | −13.2 | −16.8 | −11.2 |

  - So with the corrected code, NEO − NEO (first ev.) is positive on all three runs (+16.9, +12.5, +7.6). With the authors' code it scatters around 0 (−7.2 to +6.7).

## 3. What only the server runs show

- **C3 on 100 tasks (seeds 0–99), as extra runs:**
  - authors' code: +2.2 [−2.5, +6.9], p = 0.46;
  - corrected code: +13.6 [+8.1, +19.0], p = 6.1e-6, with NEO better on 64 of 100.
- **One bug fix at a time, seeds 0–19** ([ABLATION.md](ABLATION.md)):
  - **SP-novelty.** B1 and B3 together freeze it after the first option update. Fixing either one alone gives 13–16; all fixes give 11.6 (paper 11.4). B2, B5 and B6 change nothing.
  - **NEO (first ev.).** B4 alone costs 14.6 points (p = 0.076) and B3 alone 10.0 (p = 0.008).
    - A B3 variant that counts dead ends but leaves the goal at 0 costs 9.5. So the uncounted dead ends help NEO (first ev.), not the uncounted goal.
    - NEO with four eigenvectors hardly reacts to the fixes: all fixes but B4 give +1.9, all fixes −2.0.
  - **Q-learning-novelty.** Both readings of the appendix's bonus β/√N(s) stay at AUC ≤ 0.2.
    - Optimistic initial Q-values (not in the paper) raise coverage to 98 %, and every task reaches the goal in training. The AUC is still only 0.1.
- **Eigen-options.**
  - Seed 0: `ArpackNoConvergence` after 6.3 h.
  - Seed 3: finished in 0.4 h but never reaches the goal.
  - Seeds 1, 2, 4: still running after 13 h.
  - This matches the paper's "the solver would crash".

## 4. Your B4 change (90766f5)

- **Merged and checked.** `neo_ablation.py` follows it now and reproduces your new `neo_fixes.py` bit for bit (SP-novelty and NEO (first ev.), seed 0).
- **Rerun.** All 320 server runs that have B4 fixed and use options were rerun with it. The pre-merge runs are kept in `results/old_b4/`, and the CSV has both.
- **Averages of the corrected code: unchanged.** Over 100 tasks NEO's evaluation curves are identical, and NEO (first ev.) moves by 0.8 on 3 tasks.
- **Ablation rows that keep the other bugs: they move.** Evaluation now draws fewer random numbers, which shifts the random stream of training. Only-B4 NEO (first ev.) went from 34.8 to 43.1 (per-task SD 25, p = 0.32), so it is noise.

## 5. To agree on

- **Poster, C3** (Yilin's edit, not yet on Overleaf).
  - The 20-task table stays the main result, now one row per machine with the authors' and the corrected code. The cluster row uses your set 4: +0.4 / +12.5. It no longer uses +16.9 from the superseded set.
  - The 100-task runs appear only in small print, because they were extra runs.
  - The C3 verdict now reads "inconclusive with the authors' code; holds once the bugs are fixed".
- **RUN_VARIANTS.md §5** names set 1 (laptop) as the main set for C3 on NYC. The per-machine table above may serve the report better. A single machine's 20 tasks can show either sign.
- **The paper-settings result (NEO (first ev.) ahead by 6.5)** does not contradict the corrected-code result. That version keeps B3, and B3 alone gives NEO (first ev.) about 10 points. But its tasks start elsewhere (S4), so it cannot be compared task by task.
- **Report.** Your new subsection "Additional Check: Corrections to the Author's Code" could use the per-bug numbers from [ABLATION.md](ABLATION.md). I can draft bullets if you like.
- **Request.** Could you share your set 4 pkls (original, fixed, paper_settings)? With them I can check SP-novelty and Q-learning-novelty bit for bit, and add your NEO runs to the per-task comparison.
