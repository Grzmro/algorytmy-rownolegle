# Wspólne ustawienia środowiska dla skryptów na klastrze Ares (Cyfronet).
# Użycie: source slurm/env.sh   (z katalogu głównego repozytorium)
#
# Zmienne, które można nadpisać przed wywołaniem:
#   PY_MODULE  - moduł Pythona (sprawdź: module avail python), domyślnie "python"
#   VENV_DIR   - katalog środowiska wirtualnego, domyślnie $SCRATCH/mcts-nc-venv
#
# Uwaga: modułu CUDA nie ładujemy - numba-cuda[cu12] ma własne biblioteki CUDA 12
# z PyPI, a z węzła potrzebny jest tylko sterownik NVIDIA.

PY_MODULE="${PY_MODULE:-python}"
if [ -n "${SCRATCH:-}" ]; then
    VENV_DIR="${VENV_DIR:-$SCRATCH/mcts-nc-venv}"
else
    VENV_DIR="${VENV_DIR:-$(pwd)/.venv}"
fi

# Lmod i skrypt activate nie zawsze działają przy "set -u" - wyłączamy je na chwilę.
case $- in *u*) _mcts_had_u=1; set +u ;; *) _mcts_had_u=0 ;; esac

if command -v module >/dev/null 2>&1; then
    module purge >/dev/null 2>&1 || true
    module load "$PY_MODULE"
fi

if [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

if [ "$_mcts_had_u" = 1 ]; then set -u; fi
unset _mcts_had_u

export PYTHONUNBUFFERED=1
# katalog wyników: results/ares_<partycja>_<job id>
export MCTS_RESULTS_TAG="${MCTS_RESULTS_TAG:-ares_${SLURM_JOB_PARTITION:-local}_${SLURM_JOB_ID:-manual}}"
