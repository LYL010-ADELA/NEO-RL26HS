#!/bin/bash
#SBATCH --job-name=neo_fixcmp
#SBATCH --partition=short
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-239
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Authors' code vs corrected code (neo_fixes.py) vs authors' code with the paper's settings (paper_settings.py), frozen NYC graph:
# 3 versions (original, fixed, paper_settings) x 4 methods x 20 seeds = 240 array tasks, one run each. Submit from this folder:
#   mkdir -p logs && CONDA_ENV=neo312 sbatch run_fix_comparison.sh   (neo312 = the versions of requirements.txt, as in RUN_VARIANTS.md)
# Then: python plot_fix_comparison.py

VERSIONS=(original fixed paper_settings)
METHODS=(neo neo1 sp qlnov)
SEED=$((SLURM_ARRAY_TASK_ID % 20))
METHOD=${METHODS[$(((SLURM_ARRAY_TASK_ID / 20) % 4))]}
VERSION=${VERSIONS[$((SLURM_ARRAY_TASK_ID / 80))]}

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

source /work/cewallar/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV:-neo}  # e.g. CONDA_ENV=neo312: the versions of requirements.txt
export PYTHONNOUSERSITE=1
OUT=${FIX_COMPARISON_DIR:-/work/cewallar/PhD_UZH/Reinforcement_Learning_NEO/fix_comparison}

cd "$SLURM_SUBMIT_DIR"
echo "version: $VERSION  method: $METHOD  seed: $SEED  node: $(hostname)  start: $(date)"
python -u run_fix_comparison.py --version "$VERSION" --method "$METHOD" --seed "$SEED" --out "$OUT"
status=$?
echo "end: $(date)  exit code: $status"
exit $status
