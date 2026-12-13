Novel Exploration via Orthogonality (published @ NeurIPS 2025: https://openreview.net/forum?id=yJS1eZSNUv)

Abstract:
Efficient exploration remains one of the key open problems in reinforcement learning. Discovering novel states or transitions efficiently requires policies that effectively direct the agent away from regions of the state space that are already well explored. We introduce Novel Exploration via Orthogonality (NEO), an approach that automatically uncovers not only which regions of the environment are novel but also how to reach them by leveraging Laplacian representations. NEO uses the eigenvectors of a modified graph Laplacian to induce gradient flows from states that are frequently visited (less novel) to states that are seldom visited (more novel). We show that NEO’s modified Laplacian yields eigenvectors whose extreme values align with the most novel regions of the state space. We provide bounds for the eigenvalues of the modified Laplacian; and we show that the smoothest eigenvectors with real eigenvalues below certain thresholds provide guaranteed gradients to novel states for both undirected and directed graphs. In an empirical evaluation in online, incremental settings, NEO outperformed related state-of-the- art approaches, including eigen-options and cover options, in a large collection of undirected and directed domains with varying structures.

To run the empirical experiments, run the code in:
Main_Evals.ipynb for all domains except the NYC domain, and run the code in:
NYC_Street_Evals.ipynb for the NYC domain.

After running the code, plots are created in the file:
Plots.ipynb


----------------------------------------------------------------------
Reproduction notes (RL26HS student project)

Corrections to the authors' code:
We found several bugs in the authors' code (see DEVIATIONS.md, B1-B12). The original files are left
unchanged, so that our reproduction runs what the authors ran. A corrected version is in neo_fixes.py:
  B1  an option that is running when an episode ends no longer continues in the next episode
  B2  SP-novelty: nodes that cannot reach the target get the worst distance (was 0 = the target's value)
  B3  the goal or dead end an episode ends in is counted as visited
  B4  evaluation is greedy (epsilon = 0), as stated in the paper (was 0.1)
  B5  option value update: discount gamma^tau (was gamma^(tau+1)), no bootstrap from the goal
  B6  reaching the goal does not start a new option
Each fix, with the original and corrected code, the evidence and its effect, is explained in
README_corrections.md. The comparison of both versions on NYC (20 seeds) is run with
run_fix_comparison.sh and plotted with plot_fix_comparison.py (figures in plots_fix_comparison/).

Which code version (as published / corrected / as published + paper settings), software environment and graph each
result set uses, and where the results and figures are: RUN_VARIANTS.md.
