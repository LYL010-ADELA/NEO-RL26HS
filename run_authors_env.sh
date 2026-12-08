#!/bin/bash
# NYC runs of the authors' code (run_nyc.py) in an env with the authors' package versions,
# on a plain Linux machine without SLURM. Used for analysis/nyc/C3_AUTHORS_ENV.md.
#
# One-time setup (conda):
#   conda create -y -n neo-authors --override-channels -c conda-forge python=3.11.9 pip
#   conda run -n neo-authors python -m pip install --only-binary=:all: -r requirements_authors_env.txt
#
# Usage: ./run_authors_env.sh "<methods>" <first seed> <last seed>
#   ./run_authors_env.sh "neo neo1 sp qlnov" 0 19   # first batch: all methods, seeds 0-19
#   ./run_authors_env.sh "neo neo1" 20 99           # second batch: more tasks for C3
# Options (environment variables):
#   PY        python of the env      (default: $HOME/miniconda3/envs/neo-authors/bin/python)
#   OUT       result folder           (default: results/authors_env)
#   PARALLEL  runs at the same time   (default: 9; one NEO run peaks at about 5 GB RAM)
#
# Every run is single-threaded, as in run_fix_comparison.sh. Runs whose result file exists are
# skipped, so the script can be restarted. Progress goes to stdout: "done <method> <seed>" or "FAILED ...".
set -u
cd "$(dirname "$0")"
METHODS=${1:?methods, e.g. "neo neo1"}; FIRST=${2:?first seed}; LAST=${3:?last seed}
export PY=${PY:-$HOME/miniconda3/envs/neo-authors/bin/python}
export OUT=${OUT:-results/authors_env}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT" logs/authors_env

# seeds outer, methods inner: partial results already pair up across methods
for s in $(seq "$FIRST" "$LAST"); do for m in $METHODS; do echo "$m $s"; done; done |
xargs -P "${PARALLEL:-9}" -n 2 sh -c '
  k=4; [ "$0" = neo1 ] && k=1
  [ -e "$OUT/nyc_$0_k${k}_seed$1.pkl" ] && exit 0
  "$PY" run_nyc.py --method "$0" --seed "$1" --out "$OUT" > "logs/authors_env/$0_seed$1.log" 2>&1 \
    && echo "$(date +%T) done $0 $1" || echo "$(date +%T) FAILED $0 $1"'
echo "$(date +%T) all finished"
