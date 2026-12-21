"""Referencyjny, sekwencyjny MCTS na CPU (punkt odniesienia dla wersji GPU).

Pętla MCTS (Selection z UCB1 -> Expansion -> Simulation -> Backpropagation)
jest kompilowana przez ``numba.njit`` z tych samych funkcji co wersja GPU
(``game.build_game`` + ``tree.build_tree``), więc porównanie mierzy wyłącznie
efekt zrównoleglenia, a nie różnice w implementacji.

Tryby zatrzymania:
* ``n_simulations`` -- stała liczba symulacji (playoutów),
* ``time_limit``    -- limit czasu na ruch [s]; pętla jest wykonywana w paczkach
  (``_run`` w nopython), a czas sprawdzany w Pythonie między paczkami.
"""

import math
import time

import numpy as np
from numba import float32, njit

from .common import DEFAULT_C, SearchResult, root_summary
from .game import CELLS, COLS, ROWS, GameState
from .game import CPU as G
from .game import seed_cpu_rng
from .tree import build_tree

T = build_tree(njit, G)
_select_expand = T.select_expand
_backprop = T.backprop
_leaf_winner = T.leaf_winner
_playout_value = T.playout_value
_rollout = G.rollout


@njit
def _reset(first_child, visits, score, n_nodes):
    first_child[0] = -1
    visits[0] = 0
    score[0] = 0
    n_nodes[0] = 1


@njit
def _run(root_board, root_heights, player, first_child, visits, score, n_nodes,
         capacity, n_iters, c_explore, playouts_per_leaf, path,
         board, heights, rboard, rheights, states):
    c = float32(c_explore)
    for _ in range(n_iters):
        board[:] = root_board
        heights[:] = root_heights
        length, p, status = _select_expand(board, heights, player, first_child, visits, score,
                                           n_nodes, 0, capacity, c, path, states, 0)
        if status != 0:
            s1 = playouts_per_leaf * _playout_value(_leaf_winner(p, status))
        else:
            s1 = 0
            for _k in range(playouts_per_leaf):
                rboard[:] = board
                rheights[:] = heights
                s1 += _playout_value(_rollout(rboard, rheights, p, states, 0))
        _backprop(path, length, 3 - p, playouts_per_leaf, s1, visits, score)


@njit
def _root_children(root_heights, first_child, visits, score, out_v, out_s):
    fc = first_child[0]
    i = 0
    for c in range(COLS):
        out_v[c] = 0
        out_s[c] = 0
        if root_heights[c] < ROWS:
            if fc >= 0:
                out_v[c] = visits[fc + i]
                out_s[c] = score[fc + i]
            i += 1


class MCTSCPU:
    """Sekwencyjny MCTS na jednym rdzeniu CPU."""

    variant = "cpu"

    def __init__(self, c_explore=DEFAULT_C, max_nodes=4_000_000, playouts_per_leaf=1,
                 seed=0, chunk_time=0.005):
        self.c_explore = float(c_explore)
        self.capacity = int(max_nodes)
        self.playouts_per_leaf = int(playouts_per_leaf)
        self.seed = int(seed)
        self.chunk_time = float(chunk_time)

        self.first_child = np.full(self.capacity, -1, dtype=np.int32)
        # te same typy co na GPU (int64: bez przepełnienia przy bardzo długich wyszukiwaniach)
        self.visits = np.zeros(self.capacity, dtype=np.int64)
        self.score = np.zeros(self.capacity, dtype=np.int64)
        self.n_nodes = np.zeros(1, dtype=np.int64)
        self._path = np.zeros(CELLS + 1, dtype=np.int32)
        self._board = np.zeros(CELLS, dtype=np.int8)
        self._heights = np.zeros(COLS, dtype=np.int8)
        self._rboard = np.zeros(CELLS, dtype=np.int8)
        self._rheights = np.zeros(COLS, dtype=np.int8)
        self._states = np.zeros(1, dtype=np.uint64)  # na CPU nieużywane (sygnatura wspólna z GPU)
        self._out_v = np.zeros(COLS, dtype=np.int64)
        self._out_s = np.zeros(COLS, dtype=np.int64)
        seed_cpu_rng(self.seed)

    @property
    def label(self):
        return "cpu" if self.playouts_per_leaf == 1 else f"cpu_ppl{self.playouts_per_leaf}"

    def warmup(self):
        """Kompilacja JIT przed pomiarami (potem ziarno jest ustawiane ponownie)."""
        state = GameState()
        self.search(state.board, state.heights, state.player, n_simulations=64)
        self.search(state.board, state.heights, state.player, time_limit=0.01)
        seed_cpu_rng(self.seed)

    def _iterate(self, board, heights, player, n_iters):
        _run(board, heights, player, self.first_child, self.visits, self.score, self.n_nodes,
             self.capacity, n_iters, self.c_explore, self.playouts_per_leaf, self._path,
             self._board, self._heights, self._rboard, self._rheights, self._states)

    def search(self, board, heights, player, n_simulations=None, time_limit=None):
        if (n_simulations is None) == (time_limit is None):
            raise ValueError("podaj dokładnie jedno: n_simulations albo time_limit")
        board = np.ascontiguousarray(board, dtype=np.int8)
        heights = np.ascontiguousarray(heights, dtype=np.int8)
        player = int(player)

        start = time.perf_counter()
        _reset(self.first_child, self.visits, self.score, self.n_nodes)
        iterations = 0
        if n_simulations is not None:
            iterations = max(1, math.ceil(int(n_simulations) / self.playouts_per_leaf))
            self._iterate(board, heights, player, iterations)
        else:
            deadline = start + float(time_limit)
            chunk = 16
            while True:
                t0 = time.perf_counter()
                self._iterate(board, heights, player, chunk)
                t1 = time.perf_counter()
                iterations += chunk
                remaining = deadline - t1
                per_iter = max((t1 - t0) / chunk, 1e-9)
                if remaining < per_iter:
                    break
                # paczka ~chunk_time, nie dłuższa niż pozostały czas, rośnie stopniowo
                target = int(min(self.chunk_time, 0.9 * remaining) / per_iter)
                chunk = max(1, min(target, 16 * chunk))
        _root_children(heights, self.first_child, self.visits, self.score, self._out_v, self._out_s)
        move, visits, q = root_summary(heights, self._out_v, self._out_s)
        elapsed = time.perf_counter() - start
        return SearchResult(
            move=int(move), visits=visits.copy(), q=q,
            playouts=int(self.visits[0]), iterations=int(iterations),
            nodes=int(min(self.n_nodes[0], self.capacity)), elapsed=elapsed,
        )
