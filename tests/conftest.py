import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _gpu_available():
    try:
        from mcts_nc.mcts_gpu import gpu_available
        return gpu_available()
    except Exception:
        return False


GPU = _gpu_available()
requires_gpu = pytest.mark.skipif(not GPU, reason="brak GPU z obsługą CUDA")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: długi test (symulator CUDA)")
