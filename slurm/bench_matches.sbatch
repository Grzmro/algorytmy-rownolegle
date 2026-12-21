#!/bin/bash
#SBATCH --job-name=mcts-matches
#SBATCH --partition=plgrid-gpu-v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# Konto podaj przy wysyłaniu:  sbatch -A <grant>-gpu slurm/bench_matches.sbatch
# Inne silniki / liczba partii:
#   sbatch -A <grant>-gpu --export=ALL,GPU_A=gpu:shared:1024x32,GAMES=60 slurm/bench_matches.sbatch
#
# Siła gry MCTS GPU vs MCTS CPU przy stałym czasie na ruch (0,1 / 0,5 / 1,0 s).
# Szacowany czas: GAMES * ~36 ruchów * (suma limitów) na każdą parę silników,
# np. 40 partii -> ~40 * 36 * 1.6 s ~ 40 min na parę (3 pary + rozgrzewka ~ 2,5 h).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
echo "Wyniki: results/$MCTS_RESULTS_TAG"
nvidia-smi

GAMES="${GAMES:-40}"
OPENINGS="${OPENINGS:-20}"
# tree parallelization: konfiguracja najlepsza lokalnie oraz większa siatka pod 80 SM V100
GPU_A="${GPU_A:-gpu:shared:512x64}"
GPU_A2="${GPU_A2:-gpu:shared:2048x32}"
# root + leaf parallelization dla porównania
GPU_ROOT="${GPU_ROOT:-gpu:block:256x128}"

# poprawność: oba silniki vs gracz losowy
python scripts/bench_matches.py --a cpu --b random --sims 2000 --games 20
python scripts/bench_matches.py --a "$GPU_A" --b random --sims 20000 --games 20

# równa liczba symulacji: koszt zrównoleglenia dla jakości drzewa
python scripts/bench_matches.py --a "$GPU_A" --b cpu --sims 100000 --games "$GAMES" --openings "$OPENINGS"

# główny eksperyment: stały limit czasu na ruch
for A in "$GPU_A" "$GPU_A2" "$GPU_ROOT"; do
    python scripts/bench_matches.py --a "$A" --b cpu --time-limits 0.1 0.5 1.0 \
        --games "$GAMES" --openings "$OPENINGS"
done

python scripts/plot_results.py --tag "$MCTS_RESULTS_TAG"
