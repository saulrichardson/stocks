#!/bin/bash
#SBATCH --job-name=surfAAE
#SBATCH --partition=cs
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=surfAAE.%j.out
#SBATCH --error=surfAAE.%j.err

set -euo pipefail

module purge
module load python/3.11

PROJECT_ROOT=$SCRATCH/surface_project
REPO_DIR=$PROJECT_ROOT/repo
ENV_DIR=$PROJECT_ROOT/.venv
DATA_DIR=$PROJECT_ROOT/surfaces
MODEL_OUT=$PROJECT_ROOT/models/surface_aae.pt

if [ ! -d "$ENV_DIR" ]; then
  python -m venv "$ENV_DIR"
  source "$ENV_DIR/bin/activate"
  pip install --upgrade pip
  pip install -r "$REPO_DIR/requirements.txt"
else
  source "$ENV_DIR/bin/activate"
fi

cd "$REPO_DIR"

python scripts/train_surface_aae.py "$DATA_DIR" \
  --latent-dim 128 \
  --epochs 50 \
  --batch-size 16 \
  --lr 1e-3 \
  --device cpu \
  --output "$MODEL_OUT"
