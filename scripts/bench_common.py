"""Wspólne narzędzia skryptów benchmarkowych."""

import csv
import datetime as _dt
import os
import platform
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):  # polskie znaki także przy przekierowaniu do pliku (Windows)
    sys.stdout.reconfigure(encoding="utf-8")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcts_nc import DEFAULT_C, GameState, MCTSCPU  # noqa: E402

RESULTS = ROOT / "results"


def parse_engine(spec, seed=0, c_explore=DEFAULT_C, mem_budget_mb=2048):
    """Tworzy silnik z opisu tekstowego.

    * ``cpu``                   -- sekwencyjny MCTS na CPU,
    * ``gpu:block:BxT``         -- B niezależnych drzew (bloków) po T symulacji z liścia,
    * ``gpu:shared:BxT``        -- jedno drzewo współdzielone przez B bloków (virtual loss).
    * ``gpu:...:BxT:thread``    -- jak wyżej, ale Selection wykonuje jeden wątek (bez warpu).
    """
    parts = spec.split(":")
    if parts[0] == "cpu":
        return MCTSCPU(c_explore=c_explore, seed=seed)
    if parts[0] == "gpu" and len(parts) in (3, 4):
        from mcts_nc.mcts_gpu import MCTSGPU
        blocks, threads = (int(x) for x in parts[2].lower().split("x"))
        selection = parts[3] if len(parts) == 4 else "warp"
        return MCTSGPU(variant=parts[1], n_blocks=blocks, threads=threads, c_explore=c_explore,
                       seed=seed, mem_budget_mb=mem_budget_mb, selection=selection)
    raise ValueError(f"nieznany silnik: {spec!r} (np. cpu, gpu:block:128x64, gpu:shared:64x128)")


def engine_fields(engine):
    if engine.variant == "cpu":
        return {"engine": engine.label, "device": "cpu", "variant": "cpu", "blocks": 1, "threads": 1,
                "selection": "cpu"}
    return {"engine": engine.label, "device": "gpu", "variant": engine.variant,
            "blocks": engine.n_blocks, "threads": engine.threads, "selection": engine.selection}


def test_positions(n, seed=2024, min_moves=4, max_moves=16):
    """Pusta plansza + ``n - 1`` pozycji po losowej liczbie losowych ruchów (nieterminalnych)."""
    rng = random.Random(seed)
    positions = [GameState()]
    while len(positions) < n:
        state = GameState()
        for _ in range(rng.randint(min_moves, max_moves)):
            state.play(rng.choice(state.legal_moves()))
            if state.done:
                break
        if not state.done:
            positions.append(state)
    return positions


def _cpu_model():
    """Model procesora: na Linuksie z /proc/cpuinfo (platform.processor() daje tam tylko "x86_64")."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment_info():
    info = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        # nazwa węzła tylko na klastrze (lokalnie nie zapisujemy nazwy komputera)
        "host": platform.node() if os.environ.get("SLURM_JOB_ID") else "",
        "python": platform.python_version(),
        "cpu": _cpu_model(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
    }
    try:
        import numba
        info["numba"] = numba.__version__
        from numba import cuda
        if cuda.is_available():
            dev = cuda.get_current_device()
            name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
            info["gpu"] = name
            info["gpu_cc"] = "%d.%d" % dev.compute_capability
            info["gpu_sms"] = dev.MULTIPROCESSOR_COUNT
    except Exception as exc:  # pragma: no cover
        info["gpu_error"] = repr(exc)
    return info


def results_dir(name=None):
    """Katalog wyników: ``results/<name>``; domyślnie $MCTS_RESULTS_TAG albo ``local``."""
    name = name or os.environ.get("MCTS_RESULTS_TAG") or "local"
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


class CsvWriter:
    """Dopisuje wiersze do CSV (nagłówek przy tworzeniu pliku), z flush po każdym wierszu."""

    def __init__(self, path, fieldnames):
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        new = not self.path.exists()
        self.file = open(self.path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames, extrasaction="ignore")
        if new:
            self.writer.writeheader()

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_env(out_dir, extra=None):
    import json
    info = environment_info()
    if extra:
        info.update(extra)
    with open(Path(out_dir) / "environment.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info
