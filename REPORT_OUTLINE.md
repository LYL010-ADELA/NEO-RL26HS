# Report outline: [Re] Novel Exploration via Orthogonality

A thread to follow while writing `main.tex`. One section per heading, a few bullets on what goes in.

## Abstract
- Scope (Theorem 3.3, NYC, other cities) and what we did (re-derived, reran, fixed, extended)
- Main verdicts in one sentence each

## 1. Introduction
- Why exploration with sparse rewards is hard, and why graphs and Laplacian eigenvectors help
- NEO in a few lines, and our contributions as a short list

## 2. Scope of reproducibility
- Claims C1 (theorem), C2 (NEO beats baselines on NYC), C3 (several eigenvectors help), extension (other cities)
- How each claim is checked (proof, metric, statistical test)

## 3. Theory: Theorem 3.3
- Corrected statement and proof, the counterexample for the missing condition
- Interpretation, and what the theorem says for the parameters actually used (δ = 0.5, k = 64)

## 4. Experimental setup
- Environments, methods, hyperparameters, evaluation protocol, seeds, metrics, confidence intervals
- Code base, our runners, software and hardware (computational requirements)

## 5. Deviations from the original
- Short table of the important deviations; the full list in the appendix
- Where the code differs from the paper's text, and which one we followed

## 6. Results
### 6.1 C2: NYC reproduction
- Our curves vs the paper's Fig. 3k, with tests
- What matches and what does not (baselines, run-to-run variation between machines)
- Figure: `poster_fig_c2.py` (the paper's Fig. 3k next to ours, paper-settings runs)

### 6.2 Bugs in the authors' code
- What the bugs are, in one table
- Effect of fixing them, and of running under the paper's conditions
- Figures: `plots_fix_comparison/fix_effect_summary.pdf` (bars) and `fix_effect_curves.pdf` (SP-novelty freezes over time)

### 6.3 C3: one vs several eigenvectors
- NEO vs NEO (first ev.) on NYC and on the other cities
- Verdict
- Table: NEO − NEO (first ev.) per machine, authors' and corrected code (`analysis/nyc/RUN_COMPARISON.md` §1); no figure

### 6.4 Extension: other cities
- How the city graphs were built, the main figures
- Does NEO generalize, and where it struggles
- Figures: `plots_many_streets_paper_settings/seeds/reward_per_city_seeds20.pdf` and `final_coverage_seeds20.pdf`

### 6.5 Eigen-options on NYC (optional)
- Does the solver really fail, and why

## 7. Discussion
- Table of verdicts per claim (holds / partly / fails)
- Link between theory and experiments, limitations

### What was easy / what was difficult
- Public code and clear hyperparameters
- Missing environment, bugs, unseeded runs, machine-dependent results, changing map data

## 8. Conclusion
- Main findings in a few sentences
- Open questions and possible next steps

## Member contributions and AI use disclosure
- Who did what, for code and report
- Which AI tools were used, for which parts, and how the output was checked

## Appendix
- Full deviations and bug list, hyperparameter table
- Extra figures:
  - the as-published city runs: `plots_many_streets/seeds/reward_per_city_seeds20.pdf`, `final_coverage_seeds20.pdf`
  - `plots_many_streets_paper_settings/seeds/discovery_per_city_seeds20.pdf`, `visitation/`, `maps/city_maps.pdf`, `options/neo_eigenvalues.pdf`
- Not used: the single-seed plots (`per_city/`, `per_city_reward/`, `discovery/`) and the 5-seed plots; one seed is too noisy, and 20 seeds replace 5

## Poster
- C2: `poster_fig_c2.py`; bugs: `plots_fix_comparison/fix_effect_summary.pdf`; C3: the per-machine table; cities: `plots_many_streets_paper_settings/seeds/reward_per_city_seeds20.pdf`
- If there is room: `plots_many_streets_paper_settings/visitation/visitation_New_York.pdf` or `maps/city_maps.pdf`
