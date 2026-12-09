# All NYC runs side by side, and what the server runs added

*9 Dec 2026, Yilin. Written for Céline, to line up her PSI runs with the laptop and server runs. Updated after she shared her set 4 pkls (`results_psi/`, acc469c): section 2 now checks them run by run. Details: [ABLATION.md](ABLATION.md), [C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md).*

## Status

- All server runs are finished, except eigen-options seeds 1, 2 and 4. They had been running for over 13 h at the time of writing.
- Every run is in [all_runs_per_seed.csv](all_runs_per_seed.csv), one row per run: 1,341 laptop and server runs, plus Céline's 400 PSI runs (`python export_per_seed.py`). Each row gives the AUC, final coverage, whether evaluation ever reached the goal, and the wall clock time.
- Céline's set 4 pkls are in the repo (`results_psi/`). The laptop and server pkls stay git-ignored (about 150 MB) and are on the server.

## 1. The same 20 tasks (seeds 0–19) on every machine

The machines (CPU models on PSI from Céline, 9 Dec, `lscpu` on the compute nodes):

| | laptop | PSI, env `neo` | PSI, env `neo312` (set 4) | server, env `neo-authors` |
|---|---|---|---|---|
| CPU | Apple M4 Pro (arm64) | AMD EPYC 7702P (Zen 2) for 72 of the 160 runs, EPYC 7763 (Zen 3) for the rest | AMD EPYC 7763 (Zen 3), nodes t3wn80–91, all 240 runs | AMD EPYC 7702 (Zen 2) |
| BLAS | Accelerate | OpenBLAS (pip wheels) | OpenBLAS (pip wheels: numpy 0.3.34, scipy 0.3.31) | OpenBLAS (pip wheels: numpy 0.3.23, scipy 0.3.28) |
| numpy / scipy | 2.5.4 / 1.18.1 | 2.4.6 / 1.17.1 | 2.5.4 / 1.18.1 | 1.26.4 / 1.15.3 |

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
| NEO − NEO (first ev.) | – | +16.9 * | +12.4 | +7.6 |
| SP-novelty | – | 11.6 * | 11.6 | 11.6 |
| Q-learning-novelty | – | 0.0 * | 0.0 | 0.0 |

\* `fix_comparison_env_neo`, which RUN_VARIANTS.md marks as superseded because of the evaluation leak in B4.

Your third version, the authors' code with the paper's settings (`neo312`), gives NEO 56.8, NEO (first ev.) 63.3 (difference −6.5), SP-novelty 1.8 and Q-learning-novelty 0.0. Its start states differ (S4), so its tasks cannot be paired with the others.

NEO − NEO (first ev.) paired by task, with 95 % bootstrap CI and Wilcoxon p. The last rows first average each task over machines, which removes most of the machine noise.

| run | NEO − NEO (first ev.) [95 % CI] | NEO better | p |
|---|---|---|---|
| authors' code, laptop | +6.7 [−3.4, +17.3] | 11/20 | 0.35 |
| authors' code, PSI `neo` | −4.4 [−12.0, +3.0] | 7/20 | 0.27 |
| authors' code, PSI `neo312` | +0.4 [−12.4, +13.7] | 11/20 | 0.96 |
| authors' code, server | −7.2 [−13.7, −1.0] | 6/20 | 0.058 |
| corrected code, PSI `neo` * | +16.9 [+4.1, +29.8] | 14/20 | 0.018 |
| corrected code, PSI `neo312` | +12.4 [−0.6, +25.8] | 12/20 | 0.13 |
| corrected code, server | +7.6 [−2.8, +19.2] | 10/20 | 0.31 |
| paper settings, PSI `neo312` (other start states) | −6.5 [−16.2, +1.4] | 7/20 | 0.33 |
| **authors' code, mean of the 4 machines per task** | **−1.1 [−6.2, +3.8]** | 10/20 | 0.73 |
| **corrected code, mean of PSI `neo312` and server per task** | **+10.0 [−0.1, +20.6]** | 10/20 | 0.13 |

On 20 tasks, no single run of the current code is significant. The machine average shows the pattern more clearly, and the 100 server tasks confirm it (section 3).

## 2. Are our results the same?

Checked run by run with `check_identical.py` (evaluation curve, node and edge counts, training returns, visitation, eigenvalues of every option update), seeds 0–19:

| your set 4 (`neo312`) vs | NEO | NEO (first ev.) | SP-novelty | Q-learning-novelty |
|---|---|---|---|---|
| laptop, authors' code | 0/20 identical | 0/20 | **20/20** | **20/20** |
| server, authors' code | 0/20 | 0/20 | **20/20** | 20/20 same run; logged training return differs by ≤ 4e-15 |
| server, corrected code | 0/20 | 0/20 | **20/20** | 20/20 same run; as above |
| server, corrected code before your B4 change | 0/20 | 0/20 | 18/20 (seeds 14, 15 differ) | as above |
| server, paper settings (your code, rerun) | not run | not run | **20/20** | 20/20 same run; as above |

- **SP-novelty and Q-learning-novelty: yes, the same runs.**
  - SP-novelty is bit-identical on every machine, in both code versions.
  - Q-learning-novelty is bit-identical between PSI and the laptop. On the server the trajectory is the same: evaluation, node and edge counts and visitation are identical. Only the logged training return differs, in the last bit (≤ 4e-15). The likely cause is numpy 1.26 on the server against numpy 2.x on PSI and the laptop.
- **Your corrected runs use the new B4.** They match the server's post-merge runs on all 20 SP-novelty seeds. They differ from the pre-merge runs on exactly seeds 14 and 15, the two that the B4 change altered.
- **Your paper-settings code reproduces.** I reran it on the server for SP-novelty and Q-learning-novelty, seeds 0–19 (`run_fix_comparison.py --version paper_settings`). SP-novelty is bit-identical to your runs on all 20 seeds. Q-learning-novelty gives the same runs, with the same last-bit difference in the logged training return (≤ 4e-15).
- **`export_per_seed.py` with your change:** run here, it reproduces your CSV exactly (1,741 rows, no differing value).
- **NEO and NEO (first ev.): no run matches across machines, and none can.**
  - ARPACK's eigenvalues already differ at the first option update, by 6e-16 to 4e-13, and from epoch ~26 on the runs diverge ([C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md)).
  - This holds even for the laptop and `neo312`, which have the same package versions but a different CPU and BLAS.
  - So every machine is another random draw of the same 20 tasks. A paired per-task difference has an SD of about 24 points, so 20-task means can differ by several points.
  - Your numbers and mine are within that.
  - Which machines agree most, per task (Pearson r of the 20 AUCs, authors' code):
    - For NEO (first ev.), the server and PSI env `neo` agree most (r = 0.90; the other pairs 0.40–0.78).
    - The server's EPYC 7702 is the same Zen 2 chip as the 7702P nodes that ran part of the `neo` runs, which could add to that agreement.
    - It is only a hint. No run is identical, because numpy, scipy and OpenBLAS differ. For NEO, the closest pair is laptop–server instead (r = 0.70). With 20 tasks these correlations are noisy.
- **What every machine agrees on:**
  - The corrected code lowers NEO (first ev.) by 13–22 points and leaves NEO nearly unchanged:

    | corrected − authors' code [95 % CI] | PSI `neo` * | PSI `neo312` | server, 20 tasks | server, 100 tasks |
    |---|---|---|---|---|
    | NEO | −0.9 [−13.3, +10.9] | −1.2 [−16.2, +12.7] | −2.0 [−13.7, +10.4] | +0.1 [−5.4, +5.7] |
    | NEO (first ev.) | −22.2 [−36.9, −7.7] | −13.2 [−28.9, +2.8] | −16.8 [−29.5, −4.7] | −11.2 [−18.4, −4.0] |

  - So with the corrected code, NEO − NEO (first ev.) is positive on all three runs (+16.9, +12.4, +7.6). With the authors' code it scatters around 0 (−7.2 to +6.7).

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
  - The 20-task table stays the main result, now one row per machine with the authors' and the corrected code. The cluster row uses your set 4: +0.4 / +12.4. It no longer uses +16.9 from the superseded set.
  - The 100-task runs appear only in small print, because they were extra runs.
  - The C3 verdict now reads "inconclusive with the authors' code; holds once the bugs are fixed".
- **RUN_VARIANTS.md §5** now names the per-machine table as the main C3 result for NYC (done in acc469c).
- **The paper-settings result (NEO (first ev.) ahead by 6.5)** does not contradict the corrected-code result. That version keeps B3, and B3 alone gives NEO (first ev.) about 10 points. But its tasks start elsewhere (S4), so it cannot be compared task by task.
- **Report.** Your new subsection "Additional Check: Corrections to the Author's Code" could use the per-bug numbers from [ABLATION.md](ABLATION.md). I can draft bullets if you like.
- **Wording "bit-identical in every environment"** (RUN_VARIANTS.md §2, DEVIATIONS D4). It is exact for SP-novelty. For Q-learning-novelty on the server, the run is the same but the logged training return differs in the last bit; DEVIATIONS D4 now says so.
