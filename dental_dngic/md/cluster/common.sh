# Sourced by the sbatch scripts.
SCR=${SCR:-/orcd/scratch/orcd/007/azhwang}
ENV=$SCR/envs/dngic-md
export PATH=$ENV/bin:$PATH          # sqm (AM1-BCC) must be found
PY=$ENV/bin/python
export OMM_PLATFORM=${OMM_PLATFORM:-CUDA}
cd "$SLURM_SUBMIT_DIR"              # submit from dental_dngic/md
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
