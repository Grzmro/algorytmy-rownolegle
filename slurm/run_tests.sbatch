#!/bin/bash
#SBATCH --job-name=mcts-tests
#SBATCH --partition=plgrid-gpu-v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x-%j.out
# Konto podaj przy wysyłaniu:  sbatch -A <grant>-gpu slurm/run_tests.sbatch
#
# Testy poprawności na V100 (logika gry CPU/GPU, taktyka MCTS, rachunek wizyt,
# limit czasu, gra z graczem losowym, równoważność selekcji warp/wątek).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi
python -m pytest -v -m "not slow" tests
