#!/bin/bash
#SBATCH -p sched_mit_buehler_gpu
#SBATCH -A mit_general
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 06:00:00
#SBATCH -J dngic-ionpair
#SBATCH -o logs/%x-%j.out
# Usage: HAP_NBFIX_LAMBDA=1.0 sbatch --export=ALL cluster/ionpair.sbatch <isobutyrate|methyl_phosphate> [ns]
# Resumable: resubmit the same command after a timeout.
source cluster/common.sh
export HAP_ECC=1 HAP_NBFIX_LAMBDA=${HAP_NBFIX_LAMBDA:-1.0}
$PY ion_pair.py run "$1" --ns "${2:-0.5}"
$PY ion_pair.py analyze "$1"
