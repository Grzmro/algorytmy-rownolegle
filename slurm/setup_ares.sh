#!/bin/bash
# Jednorazowa instalacja środowiska na Ares (uruchom na węźle logowania, z katalogu repozytorium):
#   bash slurm/setup_ares.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh

echo "Python: $(command -v python3) ($(python3 --version))"
echo "venv:   $VENV_DIR"
python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Na węźle logowania nie ma GPU - sprawdzamy tylko, że pakiety się importują.
python -c "import numba, numba.cuda, numpy; print('numba', numba.__version__, '| numpy', numpy.__version__)"
python -c "from mcts_nc import MCTSCPU; print('mcts_nc OK')"
echo "Gotowe. Zadania: sbatch -A <grant>-gpu slurm/run_tests.sbatch (oraz bench_*.sbatch)"
