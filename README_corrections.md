# Corrections to the authors' code

This file explains the bugs we found in the authors' NEO code, how `neo_fixes.py` corrects them, and how much the corrections change the results on the NYC street graph.

The original code is **not** modified. `all_functions.py` and `run_training_on_env` (in `Many_Streets_Eval.py`) stay as published, apart from the indentation fix D1, because the reproduction must run what the authors ran. The corrected version lives in a separate module, `neo_fixes.py`, and is used only for the comparison described at the end.

The short list of all deviations, including the bugs we did **not** fix (B7–B12), is in [DEVIATIONS.md](DEVIATIONS.md). Each fix below has the same number there and is marked `[Bn]` in `neo_fixes.py`.

## Overview

| # | Bug | Mainly affects | Fixed in |
|---|---|---|---|
| B1 | An option that is running when an episode ends continues in the next episode | SP-novelty, all evaluations | `run_training_on_env_fixed`, `evaluate_agent_fixed` |
| B2 | SP-novelty treats nodes that cannot reach its target as the target itself | SP-novelty | `AgentQ2Fixed.add_option` |
| B3 | The goal or dead end an episode ends in is never counted as visited | SP-novelty, NEO's count term | `run_training_on_env_fixed` |
| B4 | The "greedy" evaluation takes random actions with ε = 0.1 | all evaluation returns | `evaluate_agent_fixed`, `AgentQ2Fixed.take_prim_action` |
| B5 | The option value update discounts one step too many and bootstraps from the goal | option methods (small) | `AgentQ2Fixed.option_termination` |
| B6 | Reaching the goal can start a new option at the goal | option methods (small) | `AgentQ2Fixed.option_termination` |

## B1: options survive the end of an episode

**Where:** `GraphWorld.reset_world` (`all_functions.py:146`) and `AgentQ2.option_action` (`all_functions.py:487`).

**Problem.** An option stops only when `option_action` is called in the state after its last step. When the option's last step ends the episode, the loop breaks before that call. The episode can end in a dead end, at the goal, or at the step limit. `reset_world` only moves the agent back to the start:

```python
def reset_world(self, start_state=None, goal_state=None):
    ...
    self.agent_pos = start_state      # agent.active_option is never touched
```

As a result, `agent.active_option` still points to the old option when the next episode starts. The option is deterministic and ignores ε, so it walks the same path into the same dead end again, and the episode ends before the option can stop. **From then on, every episode runs inside the same option.** The evaluation uses a deep copy of the agent, so it inherits the stuck option too.

**Evidence.** In an instrumented NYC run (SP-novelty, seed 0), every one of the 8,696 training episodes after the first option update, and every evaluation, started with the same option already active. Coverage stayed at 3,137 states from 50k steps to the end, and 0 of 125 evaluations reached the goal. This is why SP-novelty's coverage freezes after 50k steps in all seeds.

**Fix.** Clear the option at the start of every episode and of every evaluation:

```python
state = gw.reset_world(start_state, goal_state)
running_agent.active_option = -1          # [B1]
```

## B2: SP-novelty's distances to unreachable nodes

**Where:** `AgentQ2.add_option`, SP-novelty branch (`all_functions.py:627`).

**Problem.** An SP-novelty option follows the shortest-path distance to the least-visited state, its target. The code stores the negated distance as the option's value, so the target (distance 0) has the highest value:

```python
lengths = dict(nx.single_target_shortest_path_length(new_G, target))
lengths_def = defaultdict(int, lengths)   # missing node -> 0
vec = -np.array([lengths_def[node] for node in new_G.nodes()])
```

A node that has **no path** to the target is missing from `lengths`, so `defaultdict(int, ...)` gives it distance 0. That is the target's own value. The option climbs the value greedily, so it happily steps into such nodes, which are typically dead ends and one-way sinks, instead of moving towards the target.

**Evidence.** On a small test graph, the option from node 0 went `0 → 1 → 9` into a dead end instead of following `0 → … → 4` to the real target.

**Fix.** An unreachable node gets the worst possible distance, max + 1:

```python
far = max(lengths.values()) + 1
lengths_def = defaultdict(lambda: far, lengths)   # [B2]
```

`neo_fixes.py` does this by temporarily swapping the `defaultdict` that `add_option` uses, so the rest of `add_option` runs unchanged. `defaultdict` is used nowhere else in that function.

## B3: final states are never counted

**Where:** the experiment loop `run_training_on_env`, taken from `NYC_Street_Evals.ipynb`.

**Problem.** A state's visit count is incremented at the top of each step, before the action. When an episode ends at the goal or in a dead end, the loop breaks first, so that final state is never counted. Dead ends therefore keep a count of 0 for the whole run and always look "most novel". SP-novelty keeps choosing them as targets, and NEO's count term sees them as unvisited.

**Fix.** Count the state the episode ends in:

```python
if done or len(list(G.successors(state))) == 0:
    visitation_mat[state] += 1    # [B3]
```

## B4: evaluation is not greedy

**Where:** `AgentQ2.take_prim_action` (`all_functions.py:503`) and `evaluate_agent`.

**Problem.** The paper (§6) says that during evaluation "no exploration actions are taken (ε = 0)". The evaluation calls `agent.option_action(state, False)`, but the `False` only turns off random option picks. Primitive actions still take a random action with probability ε = 0.1, because `act_randomly` is always `True`:

```python
if self.act_randomly and rnd <= self.eps:     # act_randomly is never set to False; eps = 0.1
    action = np.random.randint(0, mas)
```

So every evaluation return (AUC, final return, "seeds that reach the goal") comes from an ε = 0.1 rollout.

**Fix.** Set `agent.act_randomly = False` in `evaluate_agent_fixed`.

This exposes a second, hidden problem. If the greedy choice is an option that would end immediately in the current state, `option_termination` calls `option_action` again, which picks the same option again, and so on forever. With ε = 0.1 the random actions happened to break this loop. `AgentQ2Fixed.take_prim_action` therefore skips an option that would end at once and takes the next-best choice. It also ignores option columns for options that do not exist yet. In training, this also means a greedy pick of such an option now leads to the next-best action instead of, effectively, a random one.

A third leak: when an option ends, `option_termination` chooses the next action by calling `option_action(state)` with its default `option_explore=True`, so even in evaluation a random option could start right after an option ended. `AgentQ2Fixed.option_action` remembers the flag it was called with and passes it on.

## B5: option value update

**Where:** `AgentQ2.option_termination` (`all_functions.py:482`).

**Problem.** When an option ends after τ steps, the code updates the option's value with

```python
(gamma ** step_diff) * reward + (gamma ** (step_diff + 1)) * max_q_value_in_new_state
```

The state where the option ended is τ steps away, so the future value must be discounted by γ^τ, not γ^(τ+1). When the option reaches the goal, the code also adds γ^τ · max Q(goal), although the goal is terminal and has no future value.

**Fix.** Discount the bootstrap by γ^τ, and do not bootstrap from a terminal state:

```python
bootstrap = 0 if terminal else gamma ** tau * max_q(next_state)    # [B5]
Q[start][option] = (1 - alpha) * Q[start][option] + alpha * (gamma ** tau * reward + bootstrap)
```

`update_q_values` passes `terminal=True` when the episode ends at the goal. The effect is small: options were undervalued by about 1 %.

## B6: a new option can start at the goal

**Where:** `AgentQ2.option_termination` (`all_functions.py:485`).

**Problem.** After an option ends, the function always returns `self.option_action(state)`. This is also true when the option has just reached the goal. That call can start a new option at the goal, which then carries into the next episode (B1).

**Fix.** At a terminal state, end the option and return without choosing a new action. B1 also clears any option at the next reset.

## Not fixed

B7–B12 in [DEVIATIONS.md](DEVIATIONS.md) are left as published:

| # | Reason |
|---|---|
| B7 (Q-table columns after more than 64 options) | never happens on the street graphs |
| B8 (options picked about 10× more often than the paper describes) | a design choice that produced the paper's figures |
| B9, B11 (eigen-options and cover options) | not used in our runs |
| B10 (error bands of `chart_utils.py`) | our plots compute their own 95 % intervals |
| B12 (no λ < δ filter) | no effect on NYC |

The pessimistic novelty bonus of Q-learning-novelty (caveat 3 in the 10 Nov meeting notes) is a design question, not a bug, and is also unchanged.

## Comparison: authors' code vs corrected code

**Setup.** Frozen NYC graph (`data/nyc`), seeding as in `run_nyc.py`, 4 methods × 20 seeds, each run 2–6 minutes on one core, conda env `neo312` (the `requirements.txt` versions, [RUN_VARIANTS.md](RUN_VARIANTS.md)). The Slurm array also runs a third version, the authors' code with the paper's settings (`--version paper_settings`, DEVIATIONS.md S1–S4); it is shown in the same figures but is not part of the comparison below.

```bash
mkdir -p logs && CONDA_ENV=neo312 sbatch run_fix_comparison.sh        # 240 array tasks -> /work/.../fix_comparison/{original,fixed,paper_settings}/
python plot_fix_comparison.py                                          # figures + table -> plots_fix_comparison/
python run_fix_comparison.py --version fixed --method sp --seed 0 --out <dir>    # a single run
```

| File | Content |
|---|---|
| `neo_fixes.py` | corrected agent (`AgentQ2Fixed`), evaluation (`evaluate_agent_fixed`) and experiment loop (`run_training_on_env_fixed`) |
| `run_fix_comparison.py` | one (version, method, seed) run; `--version original` runs the authors' loop, `--version fixed` the corrected one, `--version paper_settings` the authors' loop with S1–S4 |
| `run_fix_comparison.sh` | Slurm array for all 240 runs |
| `plot_fix_comparison.py` | `fix_effect_curves.pdf`, `fix_effect_summary.pdf`, `summary.md` in `plots_fix_comparison/` |

**Results** (NYC, 20 seeds, mean; full table with 95 % intervals in `plots_fix_comparison/summary.md`):

| Method | Final coverage, authors' → corrected | Mean evaluation return (AUC), authors' → corrected | Seeds whose evaluations reach the goal |
|---|---|---|---|
| NEO | 86 % → 88 % | 49 → 48 | 20/20 → 20/20 |
| NEO (first ev.) | 83 % → 87 % | 49 → 36 | 18/20 → 18/20 |
| SP-novelty | 50 % → 60 % | 2 → 12 | 4/20 → 13/20 |
| Q-learning-novelty | 23 % → 20 % | 0 → 0 | 0/20 → 0/20 |

**What changes:**

- **NEO is not affected by the bugs.** Coverage and evaluation return are the same with both versions.
- **SP-novelty was handicapped by B1–B3.** With the corrections its coverage no longer freezes after 50k steps, and 13 instead of 4 seeds reach the goal. It still stays far below NEO, so NEO's advantage over SP-novelty holds.
- **Q-learning-novelty barely changes, and this shows the noise level.** It uses no options, and its novelty bonus uses n(s,a), not the state counts of B3, so none of the fixes changes its training. Only the evaluation changes, and since the greedy evaluation draws different random numbers, the training runs of the two versions diverge after step 0. Its 23 % → 20 % is therefore pure seed noise: coverage differences of a few points between the versions (NEO 86 → 88 %, NEO (first ev.) 83 → 87 %) are within the noise.
- **NEO (first ev.) loses evaluation return (49 → 36).** Our best guess is B4: without the 10 % random actions, a deterministic policy with only a few options can get stuck in loops. This changes the C3 comparison: with the authors' code, 1 and 4 eigenvectors perform the same; with the corrected code, NEO with 4 eigenvectors is clearly better.

**Caveat.** Both versions use the same graph, seeds, starts and goals, but not the same random trajectories (see Q-learning-novelty above), so the comparison is between two independent sets of 20 runs, not paired runs. It also applies all six corrections together. It shows how much the bugs matter in total, but not which correction causes which change. The explanation for NEO (first ev.) is not tested. Attributing effects to single bugs needs an ablation with one correction at a time.
