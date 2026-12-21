#!/bin/bash
#SBATCH -p sched_mit_buehler_gpu
#SBATCH -A mit_general
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J dngic-gpucheck
#SBATCH -o logs/%x-%j.out
# Verify CUDA platform on the V100S (sm_70) and time both systems.
source cluster/common.sh
$PY -c "import openmm as mm; p=mm.Platform.getPlatformByName('CUDA'); print('CUDA OK', mm.__version__)"
$PY -m openmm.testInstallation
HAP_ECC=1 $PY run_adsorption.py speedtest methyl_phosphate
