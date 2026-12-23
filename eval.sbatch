#!/bin/bash
# Generate held-out-fold predictions from each trained adapter (GPU), then score on
# the login node (CPU) with eval_student.py --score. See TRAINING.md.
#   sbatch eval.sbatch        # after all 5 train folds finish
#SBATCH -J silk-eval
#SBATCH -p sched_mit_buehler_gpu
#SBATCH -A mit_general
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH --array=0-4
#SBATCH -o eval_fold%a_%j.log
set -euo pipefail
S=/orcd/scratch/orcd/007/azhwang
cd "$S/silkome_design"
PY="$S/envs/silkome-v100/bin/python"
export TMPDIR="$S/tmp" HF_HOME="$S/hf"
export USE_HUB_KERNELS=NO   # do not fetch/execute fused kernels from the HF Hub
export PYTHONUNBUFFERED=1   # stream prints to the SLURM log instead of buffering
FOLD="${SLURM_ARRAY_TASK_ID:-0}"
"$PY" eval_student.py --generate --data-path sp_labels.parquet --fold "$FOLD" \
    --model "${MODEL:-Qwen/Qwen2.5-7B-Instruct}" --adapter "runs/fold$FOLD" \
    --dtype fp16 --out "preds/fold$FOLD.jsonl"
# When all folds are done, score the full out-of-fold vector (fast, CPU, login node):
#   ssh -o BatchMode=yes engaging 'cd '"$S"'/silkome_design && '"$PY"' \
#     eval_student.py --score --data-path sp_labels.parquet --preds "preds/fold*.jsonl"'
