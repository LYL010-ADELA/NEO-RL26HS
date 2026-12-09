#!/bin/bash
# All NYC runs of the bug-fix ablation and of the Q-learning-novelty bonus check (analysis/nyc/ABLATION.md),
# seeds 0-19, on one plain Linux machine with the env of run_authors_env.sh. 520 runs.
#   1. corrected code, all fixes (run_fix_comparison.py --version fixed), 4 methods       80 runs
#   2. one fix at a time, B1 ... B6, SP-novelty and NEO (first ev.)                      240 runs
#   3. every fix but one: B1, B2, B3 for SP-novelty; B4 for NEO and NEO (first ev.)      100 runs
#   4. Q-learning-novelty with the appendix's bonus ('state', 'next_state'), authors' code  40 runs
#   5. B3 for dead ends only (goal left uncounted, 'B3dead'), SP-novelty and NEO (first ev.)  40 runs
#   6. Q-learning-novelty with optimistic initial Q-values, authors' code otherwise       20 runs
# The authors' code itself (fixes = none) is results/authors_env from run_authors_env.sh.
#
# Usage: ./run_ablation_batch.sh        Options: PY, PARALLEL (default 9)
# Every run is single-threaded. Finished runs are skipped, so the script can be restarted.
# Progress goes to stdout: "done <result file>" or "FAILED <result file>".
set -u
cd "$(dirname "$0")"
export PY=${PY:-$HOME/miniconda3/envs/neo-authors/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs/ablation

k() { if [ "$1" = neo1 ]; then echo 1; else echo 4; fi; }

# one line per run: <result file> <script> <arguments>
joblist() {
  for s in $(seq 0 19); do
    for m in neo neo1 sp qlnov; do
      echo "results/fix_comparison/fixed/nyc_${m}_k$(k $m)_seed$s.pkl run_fix_comparison.py --version fixed --method $m --seed $s --out results/fix_comparison"
    done
  done
  for s in $(seq 0 19); do
    for b in B1 B2 B3 B4 B5 B6; do
      for m in sp neo1; do
        echo "results/ablation/fix-only-$b/nyc_${m}_k$(k $m)_seed$s.pkl run_ablation.py --fixes $b --method $m --seed $s"
      done
    done
  done
  for s in $(seq 0 19); do
    for b in B1 B2 B3; do
      echo "results/ablation/fix-all-but-$b/nyc_sp_k4_seed$s.pkl run_ablation.py --fixes all-$b --method sp --seed $s"
    done
    for m in neo neo1; do
      echo "results/ablation/fix-all-but-B4/nyc_${m}_k$(k $m)_seed$s.pkl run_ablation.py --fixes all-B4 --method $m --seed $s"
    done
  done
  for s in $(seq 0 19); do
    for q in state next_state; do
      echo "results/ablation/fix-none_qlbonus-$q/nyc_qlnov_k4_seed$s.pkl run_ablation.py --fixes none --method qlnov --ql-bonus $q --seed $s"
    done
  done
  for s in $(seq 0 19); do
    for m in sp neo1; do
      echo "results/ablation/fix-only-B3dead/nyc_${m}_k$(k $m)_seed$s.pkl run_ablation.py --fixes B3dead --method $m --seed $s"
    done
    echo "results/ablation/fix-none_qlinit-optimistic/nyc_qlnov_k4_seed$s.pkl run_ablation.py --fixes none --method qlnov --ql-init optimistic --seed $s"
  done
}

joblist | xargs -P "${PARALLEL:-9}" -L 1 sh -c '
  out=$0
  [ -e "$out" ] && exit 0
  log=logs/ablation/$(echo "$out" | sed "s|^results/||; s|/|__|g; s|\.pkl$|.log|")
  "$PY" "$@" > "$log" 2>&1 && echo "$(date +%T) done $out" || echo "$(date +%T) FAILED $out"'
echo "$(date +%T) all finished"
