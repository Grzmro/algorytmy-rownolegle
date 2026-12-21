#!/bin/bash
#SBATCH --job-name=mcts-throughput
#SBATCH --partition=plgrid-gpu-v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# Konto podaj przy wysyłaniu:  sbatch -A <grant>-gpu slurm/bench_throughput.sbatch
#
# 1) skalowalność GPU po siatce (blocks x threads), oba warianty, selekcja warp,
# 2) to samo dla selekcji jednowątkowej (podzbiór) - efekt optymalizacji,
# 3) wpływ długości paczki kernela (launch_time) w trybie czasowym,
# 4) tryb stałej liczby symulacji: czas i przyspieszenie względem CPU,
# 5) wykresy.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
echo "Wyniki: results/$MCTS_RESULTS_TAG"
nvidia-smi
lscpu | head -20 || true

python scripts/bench_scaling.py --variants block shared \
    --blocks 1 4 16 64 128 256 512 1024 2048 --threads 1 8 32 64 128 256 512 \
    --time 0.3 --positions 4

python scripts/bench_scaling.py --variants block shared --selections thread \
    --blocks 16 128 512 --threads 8 32 128 --time 0.3 --positions 4

python scripts/bench_scaling.py --variants shared --launch-times 0.002 0.005 0.05 \
    --blocks 256 --threads 32 128 --time 0.3 --positions 4

python scripts/bench_simulations.py --sims 10000 100000 1000000 10000000 \
    --positions 4 --repeats 3 \
    --engines cpu gpu:block:1x256 gpu:block:1024x1 gpu:block:256x128 gpu:block:1024x128 \
              gpu:shared:256x32 gpu:shared:512x128 gpu:shared:1024x256

python scripts/plot_results.py --tag "$MCTS_RESULTS_TAG"
