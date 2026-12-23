#!/bin/bash
# GRPO student training on MIT Engaging Buehler-lab V100S nodes (see TRAINING.md).
# Array over the 5 family-CV folds. Smoke-test first:
#   sbatch --array=0 --export=ALL,EPOCHS=0.02 train.sbatch
# Full run:
#   sbatch train.sbatch
# Env overrides: MODEL, EPOCHS, NGEN (num-generations), PDBS (per-device batch), GA (grad-accum).
#SBATCH -J silk-grpo
#SBATCH -p sched_mit_buehler_gpu
#SBATCH -A mit_general
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --array=0-4
#SBATCH -o grpo_fold%a_%j.log
set -euo pipefail
S=/orcd/scratch/orcd/007/azhwang
cd "$S/silkome_design"
PY="$S/envs/silkome-v100/bin/python"
export TMPDIR="$S/tmp" HF_HOME="$S/hf"      # keep tmp + model cache OFF the full home dir
export USE_HUB_KERNELS=NO   # do not fetch/execute fused kernels from the HF Hub
export PYTHONUNBUFFERED=1   # stream prints to the SLURM log instead of buffering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 32 GB V100S: reduce fragmentation
mkdir -p "$TMPDIR" "$HF_HOME"
FOLD="${SLURM_ARRAY_TASK_ID:-0}"
# sm_70 must be present, else the V100S can't run the kernels:
"$PY" -c "import torch;print('torch',torch.__version__,'| arch',torch.cuda.get_arch_list())"
"$PY" train_student.py --data-path sp_labels.parquet --fold "$FOLD" \
    --model "${MODEL:-Qwen/Qwen2.5-7B-Instruct}" --dtype fp16 \
    --per-device-batch-size "${PDBS:-1}" --grad-accum "${GA:-16}" \
    --learning-rate "${LR:-1e-6}" \
    --num-generations "${NGEN:-8}" --epochs "${EPOCHS:-2.0}" \
    --max-completion-length "${MAXCOMP:-512}" ${QUANT:+--load-4bit} \
    ${GENBATCH:+--generation-batch-size $GENBATCH} \
    --output-dir "runs/fold$FOLD"
