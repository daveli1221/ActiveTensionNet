#!/bin/bash
#SBATCH --job-name=atn-isogonal
#SBATCH --partition=caslake
#SBATCH --qos=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-143%8
#SBATCH --output=logs/atn_%A_%a.out
#SBATCH --error=logs/atn_%A_%a.err
#SBATCH --signal=B:USR1@120

set -euo pipefail
: "${ATN_PYTHON:?Set ATN_PYTHON to the absolute Python executable in your RCC environment}"
: "${ATN_RUN_DIR:?Set ATN_RUN_DIR to a new directory under /project/npmitchell/dave2}"
cd "${SLURM_SUBMIT_DIR}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/atn_mpl_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$ATN_PYTHON" rcc/check_io.py "$ATN_RUN_DIR"
# A snapshot of the manifest is made before submission; all tasks read the same file.
"$ATN_PYTHON" -u rcc/run_task.py --manifest "$ATN_RUN_DIR/manifest.jsonl" \
  --task-id "$SLURM_ARRAY_TASK_ID" --output "$ATN_RUN_DIR" &
worker=$!
trap 'kill -USR1 "$worker" 2>/dev/null || true; wait "$worker" || true; exit 124' USR1
trap 'kill -TERM "$worker" 2>/dev/null || true; wait "$worker" || true; exit 143' TERM
wait "$worker"
