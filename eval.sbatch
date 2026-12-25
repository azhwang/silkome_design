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
# Resolve the adapter: a fold killed at the walltime during epoch 2 has no top-level
# adapter (trainer.save_model never ran) but does have save_strategy=epoch
# checkpoints, so fall back to the newest checkpoint-N rather than failing.
PD="${PREDS_DIR:-preds}"; mkdir -p "$PD"
# ADAPTER=none evaluates the BASE model with no adapter, to measure what the
# untrained model reads from the in-context anchors. Pair it with PREDS_DIR so a
# base-model run does not overwrite the trained student's predictions.
if [ "${ADAPTER:-}" = "none" ]; then
    echo "fold $FOLD: BASE model ${MODEL:-Qwen/Qwen2.5-7B-Instruct}, no adapter -> $PD"
    "$PY" eval_student.py --generate --data-path sp_labels.parquet --fold "$FOLD" \
        --model "${MODEL:-Qwen/Qwen2.5-7B-Instruct}" ${QUANT:+--load-4bit} \
        --dtype fp16 --out "$PD/fold$FOLD.jsonl"
    exit 0
fi
A="runs/fold$FOLD"
# ADAPTER_MODE=epoch1 forces the FIRST epoch checkpoint on every fold, so all folds
# are evaluated after an identical amount of training even when some folds complete
# epoch 2 and others are killed at the walltime.
if [ "${ADAPTER_MODE:-}" = "epoch1" ]; then
    C=$(ls -d "$A"/checkpoint-* 2>/dev/null | sort -V | head -1)
    if [ -n "$C" ]; then A="$C"; else echo "no checkpoint under runs/fold$FOLD" >&2; exit 1; fi
elif [ ! -f "$A/adapter_config.json" ]; then
    C=$(ls -d "$A"/checkpoint-* 2>/dev/null | sort -V | tail -1)
    if [ -n "$C" ]; then A="$C"; else echo "no adapter under runs/fold$FOLD" >&2; exit 1; fi
fi
echo "fold $FOLD using adapter: $A"
"$PY" eval_student.py --generate --data-path sp_labels.parquet --fold "$FOLD" \
    --model "${MODEL:-Qwen/Qwen2.5-7B-Instruct}" --adapter "$A" \
    --dtype fp16 --out "$PD/fold$FOLD.jsonl"
# When all folds are done, score the full out-of-fold vector (fast, CPU, login node):
#   ssh -o BatchMode=yes engaging 'cd '"$S"'/silkome_design && '"$PY"' \
#     eval_student.py --score --data-path sp_labels.parquet --preds "preds/fold*.jsonl"'
