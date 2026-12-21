"""Poprawność MCTS: taktyka, rachunek wizyt, limit czasu, gra z graczem losowym."""

import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import GPU, ROOT, requires_gpu
from mcts_nc import GameState, MCTSCPU
from mcts_nc.players import MCTSPlayer, RandomPlayer, play_match

# pozycja: X ma trójkę 0-1-2 na dole i wygrywa ruchem 3
WIN_IN_ONE = [0, 6, 1, 6, 2, 5]
# pozycja: O musi zablokować kolumnę 3
MUST_BLOCK = [0, 6, 1, 6, 2]

ENGINES = ["cpu"]
if GPU:
    ENGINES += ["gpu_block", "gpu_shared"]

_cache = {}


def make_engine(kind):
    if kind not in _cache:
        if kind == "cpu":
            engine = MCTSCPU(seed=1)
        else:
            from mcts_nc.mcts_gpu import MCTSGPU
            engine = MCTSGPU(variant=kind.split("_")[1], n_blocks=32, threads=32, seed=1,
                             mem_budget_mb=256)
        engine.warmup()
        _cache[kind] = engine
    return _cache[kind]


def budget(kind):
    return 20_000 if kind == "cpu" else 200_000


@pytest.mark.parametrize("kind", ENGINES)
def test_takes_immediate_win(kind):
    engine = make_engine(kind)
    state = GameState.from_moves(WIN_IN_ONE)
    result = engine.search(state.board, state.heights, state.player, n_simulations=budget(kind))
    assert result.move == 3
    assert result.q[3] == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ENGINES)
def test_blocks_immediate_loss(kind):
    engine = make_engine(kind)
    state = GameState.from_moves(MUST_BLOCK)
    result = engine.search(state.board, state.heights, state.player, n_simulations=budget(kind))
    assert result.move == 3


@pytest.mark.parametrize("kind", ENGINES)
def test_visit_accounting(kind):
    engine = make_engine(kind)
    state = GameState.from_moves([3, 3, 4])
    result = engine.search(state.board, state.heights, state.player, n_simulations=budget(kind))
    assert result.playouts >= budget(kind)
    # każda symulacja przechodzi przez dokładnie jedno dziecko korzenia
    assert int(result.visits.sum()) == result.playouts
    if "root_visits" in result.extra:
        assert result.extra["root_visits"] == result.playouts
    assert np.all(result.visits[state.heights >= 6] == 0)
    assert np.nanmax(result.q) <= 1.0 and np.nanmin(result.q) >= 0.0


@pytest.mark.parametrize("kind", ENGINES)
@pytest.mark.parametrize("limit", [0.05, 0.3])
def test_time_limit(kind, limit):
    engine = make_engine(kind)
    state = GameState()
    result = engine.search(state.board, state.heights, state.player, time_limit=limit)
    assert result.elapsed <= limit + 0.03
    assert result.elapsed >= 0.7 * limit
    assert result.playouts > 0


@pytest.mark.parametrize("kind", ENGINES)
def test_beats_random_player(kind):
    engine = make_engine(kind)
    mcts = MCTSPlayer(engine, n_simulations=budget(kind) // 4, name=kind)
    stats = play_match(mcts, RandomPlayer(seed=5), n_games=10)
    assert stats.wins_a >= 9, str(stats)


@requires_gpu
@pytest.mark.parametrize("variant, blocks, threads", [("block", 4, 32), ("block", 2, 8),
                                                      ("block", 8, 128), ("shared", 1, 64)])
def test_warp_selection_matches_thread_selection(variant, blocks, threads):
    """Selekcja całym warpem buduje dokładnie to samo drzewo co selekcja jednym wątkiem.

    (Dla "shared" z jednym blokiem nie ma wyścigów, więc wynik jest deterministyczny.)
    """
    from mcts_nc.mcts_gpu import MCTSGPU

    state = GameState.from_moves([3, 3, 4, 2, 2, 4, 5, 1])
    visits = {}
    for selection in ("thread", "warp"):
        engine = MCTSGPU(variant=variant, n_blocks=blocks, threads=threads, seed=11,
                         selection=selection, mem_budget_mb=64)
        result = engine.search(state.board, state.heights, state.player,
                               n_simulations=blocks * threads * 300)
        visits[selection] = result.visits
    assert np.array_equal(visits["thread"], visits["warp"])


# Pozycja, w której kolumna 2 wygrywa w kilku ruchach: Selection szybko dochodzi do pozycji
# końcowych (liczonych jako T symulacji bez rozgrywki), więc wspólne drzewo robi ponad 10^9
# symulacji na sekundę. Przy licznikach int32 wizyty i score (podwojona nagroda) przepełniały
# się po ok. 1 s: q najlepszego ruchu spadało do -1, a liczba symulacji przestawała rosnąć.
OVERFLOW_POSITION = [3, 3, 2, 4, 4, 2, 5, 1, 1, 5, 0, 6, 6, 0, 2, 4]


@requires_gpu
def test_counters_do_not_overflow_on_long_search():
    from mcts_nc.mcts_gpu import MCTSGPU

    engine = MCTSGPU(variant="shared", n_blocks=512, threads=64, mem_budget_mb=256)
    engine.warmup()
    state = GameState.from_moves(OVERFLOW_POSITION)
    short = engine.search(state.board, state.heights, state.player, time_limit=0.2)
    long = engine.search(state.board, state.heights, state.player, time_limit=2.5)
    for r in (short, long):
        assert r.move == 2
        # kolumna 2 wygrywa niemal każdą symulację (przy int32 po przepełnieniu q = -1)
        assert r.q[2] > 0.9
        assert r.visits.sum() == r.extra["root_visits"] == r.playouts
        q = r.q[r.visits > 0]
        assert np.all((q >= 0.0) & (q <= 1.0))
    assert long.playouts > short.playouts


@pytest.mark.slow
def test_kernels_under_cuda_simulator():
    """Kernele GPU dają poprawny rachunek wizyt również w symulatorze CUDA (bez GPU).

    Symulator nie obsługuje intrynsyków warpu, więc sprawdzana jest selekcja jednowątkowa.
    """
    code = (
        "import warnings; warnings.simplefilter('ignore')\n"
        "from mcts_nc import GameState\n"
        "from mcts_nc.mcts_gpu import MCTSGPU\n"
        "s = GameState.from_moves([0, 6, 1, 6, 2, 5])\n"
        "for v, t in (('block', 2), ('shared', 2), ('block', 8), ('shared', 8)):\n"
        "    e = MCTSGPU(variant=v, n_blocks=2, threads=t, seed=3, mem_budget_mb=1)\n"
        "    r = e.search(s.board, s.heights, s.player, n_simulations=24 * t)\n"
        "    assert r.playouts == 24 * t and int(r.visits.sum()) == 24 * t, r\n"
        "    assert r.extra['root_visits'] == 24 * t, r\n"
        "print('ok')\n"
    )
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ok" in out.stdout
