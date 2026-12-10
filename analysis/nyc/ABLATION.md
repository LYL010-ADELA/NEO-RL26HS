# One bug fix at a time, the paper's two novelty bonuses, and eigen-options (NYC)

*9 Dec 2026. All runs on the server with the author-matched env `neo-authors` ([C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md)), NYC seeds 0–19 (and 20–99 for C3 with the corrected code), single-threaded. Full tables: [ablation_output.txt](ablation_output.txt).*

## Questions

1. **SP-novelty.** It scores 1.8 with the authors' code and 11.6 with B1–B6 fixed; the paper reports 11.4. Which bug is responsible?
2. **NEO (first ev.).** With the corrected code it loses about 20 points (PSI: 58.8 → 36.6). Why?
3. **Q-learning-novelty.** The paper gives two different novelty bonuses:
   - β/√n(s,a), in the main text (p. 7) and in the code;
   - β/√N(s), in appendix Table 3.

   Does the appendix's version reproduce the paper's AUC of 20.1?
4. **Eigen-options.** Does it run on NYC at all?

Three follow-ups came out of the answers:
- Is the goal's missing visit count what helps NEO (first ev.) in the authors' code (section 2)?
- Does C3 change with the corrected code? NEO and NEO (first ev.) were rerun with it on all 100 tasks (section 3).
- Is the pessimistic start of Q-learning-novelty the whole reason it scores 0 (section 4)?

## Setup

- **Code.** `neo_ablation.py` is the authors' training loop and agent with these switches. `run_ablation.py` runs one configuration.
  - one switch per bug (B1–B6, [DEVIATIONS.md](../../DEVIATIONS.md));
  - `B3dead`: the B3 fix for dead ends only, so the goal stays uncounted as in the authors' code;
  - the novelty bonus of Q-learning-novelty;
  - its initial Q-values (`--ql-init optimistic`).
- **Validated bit for bit** with `check_identical.py`, which compares the curves, node and edge counts, visitation and every option update's eigenvalues:
  - With no fix, it reproduces the authors' code (`results/authors_env`) for SP-novelty, NEO (first ev.) and Q-learning-novelty, seed 0.
  - With all fixes, it reproduces `neo_fixes.py` for SP-novelty and NEO (first ev.), seed 0.
  - After the two follow-up switches were added, the default settings were checked again against the existing runs (Q-learning-novelty, and SP-novelty with only B3): identical.
  - `B3dead` gives the same run as `B3` on a task whose goal is never reached in training (SP-novelty and NEO (first ev.), seed 0), as it should.
  - After Céline's change to B4 was merged (below), `neo_ablation.py` was aligned with it and checked again. Without B4 it gives the same runs as before. With all fixes it reproduces the new `neo_fixes.py` (SP-novelty and NEO (first ev.), seed 0).
- **Céline's change to B4** (commit 90766f5). In evaluation, the corrected code now also skips the random option (p = 0.1) that the authors' code may pick when an option ends.
  - Every run with B4 fixed and options was rerun with it: 320 runs, including the corrected NEO and NEO (first ev.) on all 100 tasks. Q-learning-novelty has no options and is unaffected. The tables below are the new runs.
  - Evaluation now draws fewer random numbers, so training after the first evaluation follows a different random stream. Most runs therefore differ in training, but the corrected code's averages do not move: NEO's evaluation curves are identical on all 100 tasks, and NEO (first ev.) changes by 0.8 on 3 of 100 (36.3 either way).
  - Runs that still contain the other bugs move much more per task. Only B4 fixed, NEO (first ev.): 34.8 → 43.1, with 15 of 20 tasks moving by −30 to +55 points (mean +8.3, SD 25, p = 0.32). All fixes but B1, SP-novelty: 9.6 → 11.8.
  - That SD matches the run-to-run noise of a paired NEO difference (about 24 points). It is a reminder that 20-task differences of 10–20 points can come from noise alone.
- **Runs.** `run_ablation_batch.sh`, 520 runs, about 2.5 h on 14 cores:

  | runs | what |
  |---|---|
  | 80 | corrected code (all fixes), four methods |
  | 240 | one fix at a time, B1–B6, for SP-novelty and NEO (first ev.) |
  | 100 | every fix but one: B1, B2, B3 for SP-novelty; B4 for NEO and NEO (first ev.) |
  | 40 | Q-learning-novelty with the appendix's bonus, read two ways |
  | 40 | follow-up: `B3dead` for SP-novelty and NEO (first ev.) |
  | 20 | follow-up: Q-learning-novelty with optimistic initial Q-values |

  After the merge of Céline's B4 change, the 320 runs with B4 fixed and options were rerun (about 1.5 h).

- **Baseline.** The authors' code on the same machine and seeds. Every comparison is paired by seed, which fixes the start and goal.
- **Statistics.**
  - 95 % bootstrap CI of the mean paired difference, and the Wilcoxon signed-rank p.
  - With 20 tasks the CIs are wide. A paired NEO difference has a per-seed SD of about 24 points ([C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md)).

## 1. SP-novelty: B1 and B3 freeze it together, and fixing either one is enough

| configuration | AUC [95 % CI] | change vs authors' code | seeds ever solved |
|---|---|---|---|
| authors' code | 1.8 [0.0, 4.4] | – | 4/20 |
| only B1 fixed | **15.9** [3.2, 30.8] | +14.1 [+3.2, +26.9], p = 0.012 | 8/20 |
| only B3 fixed | **13.4** [0.6, 27.4] | +11.5 [+0.5, +23.2], p = 0.011 | 9/20 |
| only B3 fixed, dead ends only (goal uncounted) | 10.2 [0.6, 23.4] | +8.3 [+0.3, +20.2], p = 0.017 | 9/20 |
| only B2, B5 or B6 fixed | 1.8 | same AUC on every seed | 4/20 |
| only B4 fixed | 1.1 | −0.8, p = 0.89 | 4/20 |
| all fixes | 11.6 [1.9, 24.7] | +9.8 [+0.5, +22.0], p = 0.013 | 13/20 |
| all fixes but B1 / B2 / B3 | 11.8 / 11.8 / 5.7 | | 11 / 13 / 10 of 20 |

Mean evaluation return per window of 25 epochs. An option update happens at the start of each window from epoch 25 on.

| SP-novelty | 0–24 | 25–49 | 50–74 | 75–99 | 100–124 |
|---|---|---|---|---|---|
| authors' code | 8.6 | 0.6 | 0.0 | 0.0 | 0.0 |
| only B1 fixed | 8.6 | 14.6 | 19.0 | 18.4 | 19.0 |
| only B3 fixed | 8.6 | 14.0 | 14.4 | 14.8 | 15.0 |
| all fixes | 5.2 | 10.8 | 11.2 | 12.8 | 18.2 |

- **The two bugs act together.**
  - Because of B3, every dead end keeps visit count 0, so SP-novelty's targets (the least-visited nodes) are dead ends.
  - Because of B1, the option that led into a dead end is never cleared, so it keeps running in every later episode.
  - With both bugs present, SP-novelty freezes after the first option update and never reaches the goal again.
- **Fixing either bug breaks the loop.** B1 alone gives 15.9 and B3 alone 13.4, both at p ≈ 0.01.
- **B2, B5 and B6 do not matter here.** B2, B5 or B6 alone leave every seed's AUC unchanged. The corrected code without the B2 fix scores 11.8, against 11.6 with it.
- **The paper's 11.4 is matched by the corrected code (11.6), not by the published code (1.8).**
- **The paper's drop at epoch 50 is not B1's signature.** The paper's SP curve drops from 20 to 10 at the second option update (epoch 50). None of our configurations drops there:
  - with B1 and B3 both present, the drop comes at the first update;
  - with either one fixed, the curve rises and then stays flat.

  [COMPARISON_WITH_PAPER.md](COMPARISON_WITH_PAPER.md) had used that drop as evidence for "bugs plus one easy task". That argument no longer holds; the text there is updated.

## 2. NEO (first ev.) with the corrected code: the evaluation protocol (B4) and the uncounted dead ends (B3)

| NEO (first ev.) | AUC [95 % CI] | change vs authors' code | final coverage |
|---|---|---|---|
| authors' code | 57.6 [49.5, 65.5] | – | 81 % |
| only B4 fixed | **43.1** [31.5, 54.6] | **−14.6** [−27.7, −1.7], p = 0.076 | 85 % |
| only B3 fixed | **47.6** [35.3, 59.8] | **−10.0** [−17.9, −3.1], p = 0.008 | 83 % |
| only B3 fixed, dead ends only (goal uncounted) | 48.2 [35.4, 60.1] | −9.5 [−17.4, −2.4], p = 0.030 | 83 % |
| only B1 fixed | 50.5 [39.0, 61.9] | −7.2 [−17.3, +2.6], p = 0.15 | 84 % |
| only B2, B5 or B6 fixed | 57.6–57.9 | ≤ +0.3 | 81–82 % |
| all fixes but B4 | 47.8 [34.9, 60.6] | −9.9 [−18.0, −2.2], p = 0.036 | 83 % |
| all fixes | 40.8 [28.1, 53.7] | −16.8 [−29.3, −4.9], p = 0.030 | 85 % |

- **B4 is about evaluation.**
  - The authors' code never switches `act_randomly` off, so it evaluates with ε = 0.1. The paper says ε = 0 (§6).
  - The fix uses ε = 0. It also makes the greedy choice skip options that would end immediately (otherwise ε = 0 loops forever) and masks options that do not exist yet. These two changes also apply during training.
  - Since Céline's change, evaluation also never picks a random option when an option ends (Setup).
- **With ε = 0, NEO (first ev.) loses 15 points, but it does not explore worse.**
  - The loss is 14.6 [1.7, 27.7] points, p = 0.076. With the B4 fix before Céline's change it was 22.9 (p = 0.006); the two runs differ by noise (Setup).
  - Its final coverage rises from 81 % to 85 %.
  - What changes is that the learned greedy policy reaches the goal less often than the same policy with 10 % random actions.
  - The effect appears before any option exists: epochs 0–24 drop from 8.6 to 5.2 for every method.
- **NEO with four eigenvectors is much less sensitive.**
  - With all other fixes on, NEO scores 52.4 without the B4 fix and 48.4 with it.
  - The corrected code as a whole moves NEO by only −2.0 [−14.1, +10.3].
- **B3 alone costs NEO (first ev.) 10 points (p = 0.008)**, about as much as B4 alone.
  - In the authors' code the goal is never counted either. On all 20 tasks its visit count stays 0, although NEO (first ev.) reaches it 42–746 times in training. With the fix, the count equals the number of goal hits.
  - So in the authors' code, the count term keeps treating the goal as unvisited.
  - **That is not what helps NEO (first ev.).** The follow-up `B3dead` counts the dead ends but leaves the goal at 0. It costs 9.5 points, almost as much as the full B3 fix (10.0). The effect comes from the uncounted dead ends.
  - SP-novelty shows the same: `B3dead` alone lifts it to 10.2 (+8.3, p = 0.017), against 13.4 for the full B3 fix. Only 3 of its 20 tasks ever reach the goal in training, so the goal count can matter there only a little.

## 3. C3 (NEO vs NEO (first ev.)): holds with the corrected code, not with the published code

| code | tasks | NEO | NEO (first ev.) | NEO − NEO (first ev.) [95 % CI] | NEO better | Wilcoxon p |
|---|---|---|---|---|---|---|
| authors' code | 0–19 | 50.5 | 57.6 | −7.2 [−13.8, −0.8] | 6/20 | 0.058 |
| all fixes but B4 | 0–19 | 52.4 | 47.8 | +4.6 [−7.4, +17.3] | 9/20 | 0.84 |
| all fixes | 0–19 | 48.4 | 40.8 | +7.6 [−2.9, +19.0] | 10/20 | 0.31 |
| authors' code | 0–99 | 49.8 | 47.6 | +2.2 [−2.5, +6.9] | 49/100 | 0.46 |
| **all fixes** | **0–99** | **49.9** | **36.3** | **+13.6 [+8.1, +19.0]** | **64/100** | **6.1e-6** |

- **With the corrected code, C3 holds on NYC.** Over 100 tasks, four eigenvectors beat one by 13.6 AUC points, p = 6.1e-6. NEO is better on 64 tasks; 8 are ties. Before Céline's B4 change it was the same +13.6 (65 tasks better, p = 5.5e-6).
- **With the published code, it does not.** On the same 100 tasks the difference is +2.2, p = 0.46 ([C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md)).
- **The bugs prop up NEO (first ev.) and leave NEO alone.** On 100 tasks, the corrected code changes NEO by +0.1 (p = 0.86) and NEO (first ev.) by −11.2 (p = 0.003). The two main causes are the ε = 0.1 evaluation (B4) and the uncounted dead ends (B3) (section 2).
- **The PSI corrected-code run** gave +16.9 on tasks 0–19, so the sign is the same on two machines.
- **On 20 tasks the sign looked like it flipped** (−7.2 with the authors' code, +7.6 with the corrected code), but neither value was significant. With 100 tasks, only the corrected-code difference is.

## 4. Q-learning-novelty: neither of the paper's bonuses reproduces 20.1

| bonus (authors' code otherwise) | AUC [95 % CI] | seeds ever solved | final coverage |
|---|---|---|---|
| 0.01/√n(s,a): main text and code | 0.0 [0.0, 0.0] | 0/20 | 23 % |
| 0.01/√N(s): appendix, current state | 0.0 [0.0, 0.1] | 1/20 | 28 % |
| 0.01/√(N(s′)+1): appendix, next state | 0.2 [0.0, 0.4] | 3/20 | 27 % |
| code's bonus, all fixes | 0.0 | 0/20 | 20 % |
| code's bonus, optimistic start Q = β/(1−γ) = 1 (follow-up, not in the paper) | 0.1 [0.0, 0.2] | 3/20 | **98 %** |
| *paper, Fig. 3k* | *20.1* | | |

- **Both readings of the appendix's bonus** raise coverage by 4–5 points but stay at an AUC of 0.0–0.2.
- **Why the formula hardly matters.**
  - Q-values start at 0, and the bonus is paid only for transitions the agent has actually made.
  - So every action the agent has tried has Q > 0, and every untried one stays at 0. The greedy choice therefore repeats tried actions, and only the ε = 0.1 random actions explore.
  - This holds for all three bonus forms. It is caveat 3 of [MEETING_2026-11-10.md](MEETING_2026-11-10.md).
- **Optimism fixes the exploration, not the score.** The follow-up starts every valid action at Q = β/(1−γ) = 1, the largest discounted sum of novelty bonuses, so untried actions are never ranked below tried ones.
  - Coverage jumps from 23 % to 98 %, and every one of the 20 tasks reaches the goal in training (zero start: none).
  - But it reaches the goal only 1–22 times per task (median 5.5), and evaluation solves at most 1 of 125 evaluations per task (AUC 0.1).
  - A probable reason: with α = 0.4, a few goal visits do not carry the goal's value back along a 64–107-step path, while every untried action still promises Q = 1.
- **The gap to the paper's 20.1 remains unexplained.** Neither of the paper's two bonus forms explains it, and neither do the bugs or the code's pessimistic start. That leaves a different task set (DEVIATIONS D16), or an implementation that differs from the published code in a way the paper does not describe.

## 5. Eigen-options: the paper's "the solver would crash" reproduces

The five seeds were started together, after the batch.

| seed | outcome | wall clock |
|---|---|---|
| 0 | `ArpackNoConvergence`: 0 of 4 eigenvectors converged after 52,251 iterations (SciPy's cap, 10 × nodes), at the option update at 100k steps | 6.3 h |
| 1 | `ArpackNoConvergence`: 0 of 4 converged after 74,531 iterations, at the option update at 100k steps | 18.6 h |
| 2 | `ArpackNoConvergence`: 0 of 4 converged after 85,911 iterations, at the option update at 200k steps | 28.7 h |
| 3 | finished; never reached the goal (AUC 0.0), final coverage 73 % | 0.4 h |
| 4 | `ArpackNoConvergence`: 0 of 4 converged after 67,331 iterations, at the option update at 100k steps | 13.7 h |

Four of the five seeds fail, all in the same way. Each failure comes after 6–29 h, almost all of it spent inside the one option update that fails.

- **What the code does.** In the directed case, eigen-options replaces the Laplacian with its polar factor, which is a dense n × n matrix. It then asks ARPACK for the four eigenvalues with the smallest real part (`eigs(which='SR')`), without shift-invert.
  - Each update takes longer as the agent's graph grows. For seed 2, the first three updates started after 24 s, 7 min and 30 min.
  - When ARPACK does not converge, it stops only at the iteration cap.
- **Same failure on two machines.** On the laptop, seed 0 failed the same way: its 4th update ran for about 2 h and then hit the cap ([MEETING_2026-11-10.md](MEETING_2026-11-10.md)).
- **Conclusion.** The paper reports that eigen-options crashes on NYC (§6), and we reproduce this: 4 of 5 seeds crash. As implemented, it is not a usable baseline on NYC. The one finished run never reaches the goal.

## What this changes for the report and poster

- **SP-novelty.** The published code scores 1.8 because B1 and B3 together freeze it after the first option update. Fixing either bug gives 13–16, and the corrected code matches the paper's 11.4.
- **C3.**
  - With the corrected code, four eigenvectors beat one on NYC: +13.6 [+8.1, +19.0] over 100 tasks, p = 6.1e-6.
  - With the published code they do not: +2.2, p = 0.46.
  - The bugs prop up NEO (first ev.), not NEO. The main ones are the ε = 0.1 evaluation, which the paper does not describe (it says ε = 0), and the uncounted dead ends.
- **NEO.** It does not depend on the bugs: the corrected code changes it by +0.1 over 100 tasks.
- **Q-learning-novelty.** Neither of the paper's two bonus forms, the bug fixes, nor an optimistic start brings it near 20.1. Optimism makes it cover 98 % of the graph, but it still almost never reaches the goal in evaluation.
- **Eigen-options.** 4 of 5 seeds crash with `ArpackNoConvergence` after 6–29 h, and the one finished run never reaches the goal. The failure is reproduced on two machines.

## Open

- **C3 with the corrected code** was run on one machine. Its NEO (first ev.) runs are machine-dependent like all NEO runs, although PSI's 20-task value has the same sign.
- **Why greedy evaluation hurts NEO (first ev.) so much more than NEO** is not yet understood. How much B4 alone costs it is also uncertain: 14.6 points now, 22.9 before Céline's change, and the two differ only by noise.

## Reproduce

```bash
# on a Linux machine with the env of run_authors_env.sh
./run_ablation_batch.sh                              # 520 runs; skips finished ones
./run_authors_env.sh "neo neo1 sp qlnov" 0 19        # the baseline (authors' code), if not there yet
CODE=fixed ./run_authors_env.sh "neo neo1" 20 99     # corrected code on 80 more tasks (C3)
./run_authors_env.sh eigen 0 4                       # eigen-options; hours per seed, may not finish
python analyze_ablation.py > analysis/nyc/ablation_output.txt
# after a code change: keep the old runs (e.g. results/old_b4/) and compare each pair with check_identical.py

# bit-identity checks of neo_ablation.py
python run_ablation.py --fixes none --method sp --seed 0 --out results/validate
python check_identical.py results/validate/fix-none/nyc_sp_k4_seed0.pkl results/authors_env/nyc_sp_k4_seed0.pkl
```
