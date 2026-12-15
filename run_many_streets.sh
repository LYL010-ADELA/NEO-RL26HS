#!/bin/bash
#SBATCH --job-name=neo_streets
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --array=0-6
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# One array task per city. Submit from this folder:
#   mkdir -p logs && sbatch run_many_streets.sh
# Single city only, e.g. Cape Town:  sbatch --array=3 run_many_streets.sh
#
# Only some methods (neo, neo1, sp, qlnov; default all four):
#   sbatch --export=ALL,METHODS="neo1" run_many_streets.sh
#
# Resources measured: 1 seed of neo+sp+qlnov <= 18 min, 5 seeds <= 1.5 h, <= 4.2 GB, ~1 core busy.
# Runtime grows linearly with seeds and methods, so raise the time limit for more.
# 20 seeds (as run_nyc.py): one array per method, so each job stays well below the 12 h limit:
#   for m in neo neo1 sp qlnov; do sbatch --partition=standard --time=06:00:00 --export=ALL,INSTANCES=20,METHODS=$m run_many_streets.sh; done

CITIES=("New York" "Zurich" "Beijing" "Cape Town" "New Delhi" "London" "Paris")
CITY="${CITIES[$SLURM_ARRAY_TASK_ID]}"
INSTANCES=${INSTANCES:-1}
METHODS=${METHODS:-"neo neo1 sp qlnov"}
# PAPER_SETTINGS=1: the authors' code with the paper's settings (paper_settings.py), files with a _papersettings suffix
PAPER_FLAG=$([ "${PAPER_SETTINGS:-0}" = 1 ] && echo --paper-settings)
# FIXED=1: the corrected code (neo_fixes.py, bugs B1-B6 fixed), files with a _fixed suffix
[ "${FIXED:-0}" = 1 ] && PAPER_FLAG="$PAPER_FLAG --fixed"
# EPOCHS=400 (with FIXED=1): train for 400 epochs instead of 125; ~3.2x the runtime, so use e.g. --partition=long --time=1-00:00:00
[ -n "${EPOCHS:-}" ] && PAPER_FLAG="$PAPER_FLAG --epochs $EPOCHS"

# keep numpy/scipy from grabbing every core on the node
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

source /work/cewallar/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV:-neo}  # e.g. CONDA_ENV=neo312: the versions of requirements.txt
# ignore packages in ~/.local (e.g. coffea pins numpy<2)
export PYTHONNOUSERSITE=1
# result pickles are large -> keep them on /work, not in the (10 GB) home quota
export NEO_RESULTS_DIR=${NEO_RESULTS_DIR:-/work/cewallar/PhD_UZH/Reinforcement_Learning_NEO/many_streets_results}
mkdir -p "$NEO_RESULTS_DIR"

cd "$SLURM_SUBMIT_DIR"
echo "City: $CITY  seeds: $INSTANCES  methods: $METHODS  $PAPER_FLAG  node: $(hostname)  start: $(date)"
python -u Many_Streets_Eval.py "$CITY" --instances "$INSTANCES" --methods $METHODS $PAPER_FLAG
status=$?
echo "end: $(date)  exit code: $status"
exit $status
