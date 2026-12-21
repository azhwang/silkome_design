#!/bin/bash
# Create the MD env in scratch (login node; run under nohup, logs to scratch).
#   nohup bash dental_dngic/md/cluster/setup_env.sh > $SCR/dngic-md-setup.log 2>&1 &
# Never installs into $HOME. Leaves envs/silkome* untouched.
set -euo pipefail
SCR=${SCR:-/orcd/scratch/orcd/007/azhwang}
ENV=$SCR/envs/dngic-md
export MAMBA_ROOT_PREFIX=$SCR/micromamba
export CONDA_PKGS_DIRS=$SCR/micromamba/pkgs
mkdir -p "$SCR/bin" "$MAMBA_ROOT_PREFIX"
MM=$(command -v micromamba || true)
if [ -z "$MM" ]; then
  MM=$SCR/bin/micromamba
  if [ ! -x "$MM" ]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$SCR" bin/micromamba
  fi
fi
# cuda-version 12.x pins a CUDA 12 runtime (CUDA 13 dropped sm_70 / V100S).
"$MM" create -y -p "$ENV" -c conda-forge \
  "python=3.11" "openmm>=8.6" "cuda-version=12.6" openmmforcefields ambertools \
  openff-toolkit rdkit packmol numpy scipy matplotlib
"$ENV/bin/python" -c "import openmm; print('openmm', openmm.__version__, [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"
ls "$ENV/bin/sqm"
