# NYC (Fig. 3k): our reproduction vs. the paper

This compares our 20-seed NYC runs with Fig. 3k of Theophilou & Şimşek (NeurIPS 2025). The paper releases no data for this figure, so we read its curves back from the figure image. We then compare with error bars on both sides.

Scripts: [`paper/digitize_fig3k.py`](../../paper/digitize_fig3k.py) (digitizer), [`compare_paper.py`](../../compare_paper.py) (tables and figure). Full printed output: [paper_comparison_output.txt](paper_comparison_output.txt).

Updated 8 Dec 2026 with the code review (bugs B1–B12 in [DEVIATIONS.md](../../DEVIATIONS.md)) and the runs with corrected code ([README_corrections.md](../../README_corrections.md), [plots_fix_comparison/summary.md](../../plots_fix_comparison/summary.md)). Unless stated otherwise, "ours" means the authors' code as published, bugs included, because that is the code that should have produced Fig. 3k.

## Bottom line

1. **The paper's NYC claim reproduces: NEO clearly beats both baselines.**
   - NEO's AUC lead over the better baseline is **44.0** in the paper (41.9–49.1 once hidden epochs are accounted for) and **50.4 [40.6, 59.6]** in ours.
   - The difference is well within sampling noise (z = −0.74).
2. **NEO's own learning curve matches within noise.**
   - The shape is the same: a step up after each option update, at epochs 25 and 50.
   - NEO's mean first reaches 50 at epoch 51 in the paper and at epoch 57 [33, 66] in ours.
   - Our NEO is lower after epoch 50 (74.4 vs 92.9). This is not significant once the paper's own sampling error is included (z = 1.65).
   - NEO does not depend on the bugs we found: with corrected code its AUC is 53.5 ± 11.0, against 54.4 ± 10.3 for the authors' code in the same runs.
3. **The baselines do not reproduce with the authors' code.**
   - Paper: Q-learning-novelty AUC 20.1 and SP-novelty 11.4.
   - Ours: 0.0 and 1.8 [0, 4.4]. For SP-novelty z = 4.7. Our Q-learning-novelty never solves a single evaluation in 20 seeds.
   - For SP-novelty, two explanations fit the paper's value equally well, and we cannot tell them apart (see [below](#why-the-baselines-differ-what-we-can-and-cannot-explain)):
     - bugs B1 and B3 in the authors' code together freeze SP-novelty after the first option update; with them fixed, SP-novelty reaches **11.6 ± 12.7**, the paper's value (fixing either one alone gives 13–16, [ABLATION.md](ABLATION.md));
     - with the bugs kept, one task in the paper's set that every method solves from epoch 0 adds about 10 points, which gives 10.1.
   - Neither explains Q-learning-novelty: the corrections leave it at 0, and the easy task covers only about half of its gap. The appendix's other form of the bonus, β/√N(s), does not help either (AUC ≤ 0.2, [ABLATION.md](ABLATION.md)).
4. **Fig. 3k's statistics differ from what the text says.**
   - The shaded band matches the plotting code's default, 1.96 × SE of each run's *running mean* with **n = 10**. It does not match the stated "2σ".
   - The curves lie on a 10-point grid, which points to **10 runs, not the 20 instances** stated in §6 and Table 2.

![paper vs ours](paper_vs_ours.png)

## How we compared, and why we trust it

### Reading the paper's numbers

Fig. 3 is a raster image (page 8 of the PDF). `paper/digitize_fig3k.py` turns it into numbers in four steps:

1. **Calibrates the axes** from the 16 gridlines (9 vertical, 7 horizontal). The worst residual is 0.44 px, which is 0.13 reward units or 0.13 epochs.
2. **Masks each curve by its colour.** The colours come from `chart_utils.color_ls`.
3. **Fits one value per epoch** (1-unit grid) by dynamic programming, choosing the polyline that best explains each colour mask. Pixels hidden by the legend, by legend text, or by a curve drawn on top count as *unknown*.
4. **Flags hidden epochs.** An epoch whose fitted point lies on unknown pixels is marked hidden: NEO 25, Q-learning-novelty 46 and SP-novelty 18 of 125 epochs.

The fitted lines on top of the original panel are in [paper_fig3k_digitized_overlay.png](paper_fig3k_digitized_overlay.png); the values are in [paper_fig3k.csv](paper_fig3k.csv).

**Validation.** We drew our own runs with the same geometry, colours, markers and legend as panel k, digitized them, and compared with the known values. Details are in [paper_digitizer_validation.txt](paper_digitizer_validation.txt).
- Visible epochs: 95.7–100 % are read to within 1 unit. The worst error is 9 units, where two curves cross.
- Hidden epochs: errors reach 20–25 units. So we never use a hidden value as a measurement; we use **bounds** instead:
  - under the legend, the true value is in [0, 10], because anything higher would show above the legend's top edge at 14;
  - under another curve, it is at most the value of the curve on top.

**Snapping to multiples of 10.** 98–100 % of visible paper values lie within 2 units of a multiple of 10. Only 0–2 % lie near an odd multiple of 5. We therefore round the paper's values to the nearest 10. By contrast, our own 20-seed NEO mean sits on an odd multiple of 5 at 46 % of epochs, as any mean over 20 binary runs would.

**Epochs 0–12 cannot be read at all.** They sit behind the legend's sample lines. Over epochs 0–20 the colour of the shaded area equals the predicted overlap of all three bands, (211, 205, 208) measured vs (212, 207, 209) predicted. The bands' half-width is 18.8, the value expected when one run out of ten succeeds at every epoch. So we take 10 as the best estimate for all three methods there, with bounds [0, 10].

### Our numbers and the tests
- **Our numbers:** 20 seeds of the original code (see [DEVIATIONS.md](../../DEVIATIONS.md)), with 95 % bootstrap CIs over seeds.
  - As in the published code, the evaluation episodes still take random actions with ε = 0.1 (bug B4; the paper says ε = 0). If the published code made Fig. 3k, the paper's curves are ε = 0.1 rollouts too, so both sides are measured the same way.
- **Metrics:** AUC (mean over all 125 epochs); means over three windows split at the option updates (0–24, 25–49, 50–124); the final value (last 10 epochs); and the first epoch at which the mean reaches 50 or 90.
- **Two tests:**
  - (a) Is the paper's value inside our 95 % CI?
  - (b) A z-test that also counts the paper's own sampling error. The paper's curve is itself a mean of about 10 runs. We assume its runs vary between seeds as much as ours do, so the combined SE is √(sd²/20 + sd²/10). We call a difference "within noise" when |z| < 2.

## Results

| Quantity | Paper (digitized) [bounds] | Ours, 20 seeds [95 % CI] | z (both errors) | Verdict |
|---|---|---|---|---|
| **NEO lead over better baseline, AUC** | **44.0** [41.9, 49.1] | **50.4** [40.6, 59.6] | −0.74 | ✅ reproduced |
| NEO, AUC | 64.1 [62.0, 64.1] | 52.2 [41.4, 62.1] | +1.23 | ✅ within noise |
| NEO, epochs 0–24 (no options yet) | 10.4 [1.2, 10.4] | 8.6 [0.2, 20.8] | – | ✅ |
| NEO, epochs 25–49 | 31.2 | 29.2 [13.4, 46.0] | +0.13 | ✅ |
| NEO, epochs 50–124 | 92.9 | 74.4 [61.1, 85.3] | +1.65 | ⚠️ within noise, but above our CI |
| NEO, final (last 10 epochs) | 96.0 | 88.5 [74.5, 99.0] | +0.67 | ✅ |
| NEO, first epoch with mean ≥ 50 | 51 | 57 [33, 66] | – | ✅ |
| NEO, first epoch with mean ≥ 90 | 58 | 96 [66, 114] (never in 8 % of resamples) | – | ⚠️ paper earlier |
| Q-learning-novelty, AUC | 20.1 [15.0, 20.1] | 0.0 [0.0, 0.0] | 0 of 20 seeds ever solve | ❌ |
| Q-learning-novelty, final | 38.0 | 0.0 | – | ❌ |
| SP-novelty, AUC | 11.4 [10.0, 11.4] | 1.8 [0.0, 4.4] | +4.69 | ❌ |
| SP-novelty, final | 10.0 | 0.0 | – | ❌ |
| *SP-novelty, AUC, corrected code (B1–B6 fixed)* | 11.4 | 11.6 ± 12.7 (95 % t-interval; 13 of 20 seeds ever solve) | ≈ 0 | *matches, but see below* |
| *Q-learning-novelty, AUC, corrected code* | 20.1 | 0.0 (0 of 20 seeds ever solve) | – | ❌ |

The two corrected-code rows come from separate runs (`run_fix_comparison.py`, 20 seeds per version, other machine). The z for SP-novelty uses the spread of those runs.

- **Per epoch:** the paper's NEO value lies inside our 95 % CI at 67 % of visible epochs and above it at the other 33 %. Those 33 % fall between epochs 53 and 111, mostly 53–91: there the paper's NEO is already at 90–100 while ours is still climbing.
- **Using only 10 seeds** (seeds 0–9, to match the paper's apparent n) gives nearly the same NEO AUC: 51.0 instead of 52.2.

## Other claims about NYC

| Paper claim | Paper | Ours | Verdict |
|---|---|---|---|
| NEO outperforms the alternatives on NYC (§6, Fig. 3k) | NEO ≫ both baselines | NEO ≫ both: exact paired Wilcoxon on AUC, p = 3.8e-6 for each (n = 19: seed 13 has AUC 0 for all three methods, so the pair is dropped). Also holds with corrected code (NEO 53.5 vs SP-novelty 11.6) | ✅ |
| Both NEO variants beat the alternatives in directed domains (§6; NEO-1 not plotted for NYC) | – | NEO (first ev.) AUC 45.5 vs ≤ 1.8; corrected code 36.6 vs ≤ 11.6 | ✅ |
| NYC graph: 10,000 nodes and 22,354 edges (Table 5) | 22,354 edges | 22,322 edges (re-downloaded from OSM, −0.14 %) | ✅ up to OSM drift |
| No complex eigenvalues for NEO (§6) | none | 8 of 320, all with \|Im\| ≤ 1e-3 | ⚠️ not exactly, but negligible |
| Eigen-options: "the solver would crash", suspected polar decomposition plus weak connectivity (§6) | crash | laptop, seed 0: ARPACK did not converge at the 4th update. Server, seeds 0–4: 4 of 5 fail the same way, seeds 0, 4, 1 at the 2nd update (after 6.3, 13.7, 18.6 h) and seed 2 at the 4th (28.7 h); seed 3 finished but never reached the goal ([ABLATION.md](ABLATION.md)) | ✅ failure reproduced on two machines; ⚠️ the cause differs from the paper's guess: the polar decomposition finishes, while ARPACK (`which='SR'` on the dense polar factor) does not converge or takes hours |
| 20 instances per method (§6, Table 2) | 20 | Fig. 3k is consistent with 10 (10-point grid) | ❌ paper is inconsistent |
| 2σ error band (§6, NeurIPS checklist) | 2σ | Fig. 3k matches 1.96 × SE of the running mean, n = 10 | ❌ paper is inconsistent |

**How we know the band rule.**
- `chart_utils.compute_conf_intervals` builds the band at epoch *j* from each run's running mean up to *j*, not from the plotted per-epoch value (DEVIATIONS B10). Its half-width is 1.96 · std / √n, unless `TWO_SIGMA` is set (it defaults to False).
- Where a curve sits at 10 because one run solves at every epoch, the running means are about [100, 0, …, 0], so std ≈ 30.
- That predicts a half-width of 18.6 for n = 10, 13.1 for n = 20, and 60 for 2σ. We measure **18.8** (all three curves, epochs 3–20) and **18.5** (SP-novelty, epochs 80–120).
- So the band also does not describe the spread of the plotted line.
- 20 runs that come in identical pairs would also produce a 10-point grid; we cannot rule that out.

## Why the baselines differ: what we can and cannot explain

1. **One easy task in the paper's instance set (explains about 10 points per method).**
   - All three paper curves sit at about 10 from epoch 0, before any option exists, and their bands overlap with the one-in-ten half-width.
   - Our 20 tasks are all 64–107 hops long. Under the code's start/goal rule, only 0.2 % of start nodes in our graph lead to a near-trivial task.
   - Adding one always-solved task to nine of our seeds gives:
     - SP-novelty 10.1 (paper 11.4), which accounts for almost all of the SP gap;
     - Q-learning-novelty 10.0 (paper 20.1), which accounts for about half of that gap;
     - NEO 57.8 (paper 64.1).
   - Such trivial tasks do occur under the code's start/goal rule (DEVIATIONS D16). The goal is the farthest node *reachable* from a random start, so a start inside a small one-way pocket gives a goal 2 hops away. In the 20-seed many-cities runs this happened in 2 of 140 tasks (New Delhi seed 18, Paris seed 11), and there every method returns 100 at every evaluation.
   - On our NYC graph it is rare: 0.2 % of starts, so about a 2 % chance that 10 runs contain one. The authors' graph snapshot may differ, so this does not rule it out.
2. **SP-novelty: bugs in the authors' code, which the paper's run probably had too.**
   - The code review found three bugs that hit SP-novelty (DEVIATIONS B1–B3):
     - **B1:** an option that is running when an episode ends is never cleared. In an instrumented run (seed 0), every training episode after the first option update, and every evaluation, started inside the same stuck option. This is why our SP-novelty coverage freezes at 50k steps in all 20 seeds.
     - **B2:** nodes that cannot reach the option's target get distance 0, the target's own value, so SP options climb into dead ends.
     - **B3:** the state an episode ends in is never counted, so dead ends stay "most novel" for the whole run.
   - With B1–B6 fixed, SP-novelty reaches AUC 11.6 ± 12.7 (13 of 20 seeds ever solve), essentially the paper's 11.4.
   - **But this is probably a coincidence**, for two reasons:
     - Fig. 3k should come from the published code, bugs included.
     - The paper's SP curve also gets worse once options exist: it drops from 20 to 10 at the second option update (epoch 50). Ours stays at 0 from epoch 26, right after the first update.
   - So two combinations explain the paper's 11.4 about equally well: **bugs + one easy task** (10.1) or **no bugs + no easy task** (11.6). The digitized curve alone cannot separate them.
   - The one-fix-at-a-time runs ([ABLATION.md](ABLATION.md)) show that the drop at epoch 50 is *not* B1's signature, as we had assumed. With B1 and B3 both present, SP-novelty freezes at the *first* update. With either one fixed, its curve rises and stays flat. None of our configurations drops at the second update. So that drop does not favour either combination.
3. **The rest of the Q-learning-novelty gap is real but unexplained.**
   - The paper's Q-learning-novelty solves a second task from about epoch 28 and up to 5 in 10 at the end.
   - Ours never solves any task. If 2 in 10 of our tasks were solvable by it, 0 of 20 would happen with probability 0.8²⁰ ≈ 1 %.
   - The bug fixes do not change this (0 of 20 seeds with the corrected code either). This is expected: Q-learning-novelty uses no options, and its bonus uses n(s,a), not the state counts of B3.
   - Candidate causes, which we cannot separate without the authors' runs:
     - a different task set (graph snapshot, start/goal rule);
     - ~~a different form of the novelty bonus~~: ruled out. Both readings of the appendix's β/√N(s) give AUC ≤ 0.2 ([ABLATION.md](ABLATION.md));
     - our finding that the code's bonus is pessimistic (meeting notes, caveat 3): untried actions keep Q = 0 below every tried one, whichever bonus form is used; the published code does not initialise optimistically.

## Limits of this comparison
- The paper's numbers are digitized, not the authors' data. Hidden epochs are bounded, not measured; they shift AUC by at most 2–5 points.
- The paper's sampling error is estimated from *our* between-seed spread.
- Our task set differs from the paper's (graph snapshot and almost certainly the instances), so NEO can only be expected to match in distribution.
- We compare one panel (NYC) only.
- NEO's runs depend on the machine. Reruns of the same code and seeds on two other machines (PSI; a server with the authors' package versions) gave bit-identical SP-novelty and Q-learning-novelty runs, but different NEO runs. NEO's AUC was 54.4 and 50.5 there, against our 52.2. The cause is rounding: ARPACK's eigenvalues differ by about 1e-14 at the first option update, which changes the options, and the runs diverge from epoch ~26 ([C3_AUTHORS_ENV.md](C3_AUTHORS_ENV.md)). The comparison with the paper holds for all three.

## What would make it definitive
1. Ask the authors for:
   - the raw evaluation returns behind Fig. 3k (their `RESULTS_*.pkl`);
   - the graph and start/goal pairs they used;
   - how many runs went into the figure.
2. Run one protocol variant with the paper's *text* rule (random goal, start farthest from it) and ε = 0 in evaluation, to see whether the baselines move toward the paper's.
3. ~~Fix one bug at a time~~: done ([ABLATION.md](ABLATION.md)). B1 and B3 each suffice to unfreeze SP-novelty; the paper's drop at epoch 50 is not B1's shape.

## Reproduce
```bash
# Paper side (needs pymupdf, which is not in requirements.txt; we used a separate environment)
python paper/digitize_fig3k.py --pdf ../NEO_paper.pdf   # -> paper_fig3k.csv, paper_fig3k_meta.json, overlay png
python paper/digitize_fig3k.py --validate               # digitizer accuracy on our own curves
# Comparison (project environment)
python compare_paper.py > analysis/nyc/paper_comparison_output.txt   # -> paper_vs_ours.png and all tables
# Corrected-code rows: see README_corrections.md (run_fix_comparison.py, plot_fix_comparison.py)
```
