#!/bin/bash
#SBATCH --job-name=measured-force
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#
# Larger-n measured unfolding-force benchmark (measured_force_benchmark.py).
# Submit from the repository root:   sbatch cluster/run_measured_force.sbatch
#
# Compute nodes often have no internet. If so, run the two download steps on
# a login node first (both skip anything already on disk):
#   python3 measured_force_benchmark.py fetch --data-dir data_measured_force
#   TORCH_HOME=$PWD/.torch python3 -c "import esm; [getattr(esm.pretrained, m)() for m in \
#     ['esm2_t12_35M_UR50D','esm2_t30_150M_UR50D','esm2_t33_650M_UR50D','esm2_t36_3B_UR50D']]"
# then submit with FETCH=0.
#
# Override any of these at submit time, e.g.
#   sbatch --export=ALL,MODELS=esm2_t33_650M_UR50D,FETCH=0 cluster/run_measured_force.sbatch
set -euo pipefail

# EDIT: activate the Python environment (needs requirements.txt + torch + fair-esm)
# module load cuda
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate silkome

DATA_DIR=${DATA_DIR:-$PWD/data_measured_force}
OUT_DIR=${OUT_DIR:-$PWD/measured_force_results}
MODELS=${MODELS:-esm2_t12_35M_UR50D,esm2_t30_150M_UR50D,esm2_t33_650M_UR50D,esm2_t36_3B_UR50D}
MAX_TOKENS=${MAX_TOKENS:-8000}   # lower (e.g. 4000) if the GPU runs out of memory on the 3B model
FETCH=${FETCH:-1}
export TORCH_HOME=${TORCH_HOME:-$PWD/.torch}   # ESM weights; the 3B model is ~11 GB

mkdir -p logs "$DATA_DIR" "$OUT_DIR"
nvidia-smi || echo "no GPU visible: embedding will run on CPU (slow for 650M/3B)"
python3 measured_force_benchmark.py   # offline self-test; stops the job if it fails

if [ "$FETCH" = "1" ]; then
  python3 measured_force_benchmark.py fetch --data-dir "$DATA_DIR"
fi
python3 measured_force_benchmark.py build --data-dir "$DATA_DIR"
python3 measured_force_benchmark.py embed --data-dir "$DATA_DIR" --models "$MODELS" --max-tokens "$MAX_TOKENS"
python3 measured_force_benchmark.py score --data-dir "$DATA_DIR" --models "$MODELS" --out "$OUT_DIR"
echo "done: see $OUT_DIR/measured_force_table.md"
