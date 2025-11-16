#!/bin/bash
#SBATCH --job-name=surfAAE-gpu
#SBATCH --partition=rtx8000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=04:00:00
#SBATCH --output=surfAAE-gpu.%j.out
#SBATCH --error=surfAAE-gpu.%j.err

set -euo pipefail

module purge
module load cuda/12.1
module load python/3.11

PROJECT_ROOT=$SCRATCH/surface_project
REPO_DIR=$PROJECT_ROOT/repo
ENV_DIR=$PROJECT_ROOT/.venv
DATA_DIR=$PROJECT_ROOT/surfaces
MODEL_OUT=$PROJECT_ROOT/models/surface_aae_gpu.pt

if [ ! -d "$ENV_DIR" ]; then
  python -m venv "$ENV_DIR"
  source "$ENV_DIR/bin/activate"
  pip install --upgrade pip
  pip install -r "$REPO_DIR/requirements.txt"
else
  source "$ENV_DIR/bin/activate"
fi

cd "$REPO_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python scripts/train_surface_aae.py "$DATA_DIR" \
  --latent-dim 128 \
  --epochs 50 \
  --batch-size 32 \
  --lr 5e-4 \
  --device cuda \
  --output "$MODEL_OUT"
