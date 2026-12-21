#!/bin/bash
#SBATCH -p sched_mit_buehler_gpu
#SBATCH -A mit_general
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH -J dngic-surface
#SBATCH -o logs/%x-%j.out
# Usage: HAP_NBFIX_LAMBDA=<x> sbatch --export=ALL cluster/surface.sbatch <molecule>
# Resumable (per-window npz + state checkpoint): resubmit after a timeout.
# On mit_preemptable add: -p mit_preemptable -t 48:00:00 --requeue
source cluster/common.sh
export HAP_ECC=1 HAP_NBFIX_LAMBDA=${HAP_NBFIX_LAMBDA:?set the lambda chosen from the ion-pair fit} HAP_RUN_DIR=runs_ecc
$PY run_adsorption.py run "$1" --ns-per-window 1.0
