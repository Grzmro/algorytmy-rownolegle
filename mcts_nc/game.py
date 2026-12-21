"""Connect 4 (6 x 7) zapisane wyłącznie na płaskich tablicach NumPy.

Reprezentacja stanu
-------------------
* ``board``   : ``int8[42]`` -- komórka (wiersz r, kolumna c) leży pod indeksem
  ``r * COLS + c``; wiersz 0 to dół planszy. 0 = puste, 1/2 = żeton gracza.
* ``heights`` : ``int8[7]``  -- liczba żetonów w kolumnie, czyli numer wiersza,
  na który spadnie kolejny żeton.
* ``player``  : 1 lub 2      -- gracz, który wykonuje ruch.

Prymitywy gry są napisane raz, jako zwykłe funkcje Pythona operujące na
typach prostych, i kompilowane przez fabrykę :func:`build_game` dwukrotnie:
przez ``numba.njit`` (CPU) oraz ``numba.cuda.jit(device=True)`` (GPU).
Dzięki temu wersja CPU i GPU wykonują dokładnie ten sam kod gry.
"""

from types import SimpleNamespace

import numpy as np
from numba import float32, int32, njit

ROWS = 6
COLS = 7
CELLS = ROWS * COLS

EMPTY = 0
P1 = 1
P2 = 2

# Wynik funkcji ``play``.
ONGOING = 0
WIN = 1  # wygrał gracz, który właśnie wykonał ruch
DRAW = 2


def build_game(jit, uniform):
    """Kompiluje prymitywy gry dekoratorem ``jit``.

    ``uniform(states, tid)`` zwraca liczbę losową z [0, 1): na CPU jest to
    generator Numby, na GPU ``xoroshiro128p_uniform_float32``.
    """

    @jit
    def count_dir(board, row, col, dr, dc, p):
        """Liczba kolejnych żetonów gracza ``p`` od (row, col) w kierunku (dr, dc)."""
        n = 0
        r = row + dr
        c = col + dc
        while r >= 0 and r < ROWS and c >= 0 and c < COLS and board[r * COLS + c] == p:
            n += 1
            r += dr
            c += dc
        return n

    @jit
    def is_win(board, row, col, p):
        """Czy żeton położony na (row, col) tworzy czwórkę gracza ``p``."""
        # pionowo wystarczy patrzeć w dół - nad ostatnim żetonem jest pusto
        if count_dir(board, row, col, -1, 0, p) >= 3:
            return True
        if count_dir(board, row, col, 0, 1, p) + count_dir(board, row, col, 0, -1, p) >= 3:
            return True
        if count_dir(board, row, col, 1, 1, p) + count_dir(board, row, col, -1, -1, p) >= 3:
            return True
        if count_dir(board, row, col, 1, -1, p) + count_dir(board, row, col, -1, 1, p) >= 3:
            return True
        return False

    @jit
    def play(board, heights, col, p):
        """Wrzuca żeton gracza ``p`` do kolumny ``col`` (ruch musi być legalny).

        Zwraca ONGOING, WIN (wygrał ``p``) albo DRAW (plansza pełna).
        """
        row = heights[col]
        board[row * COLS + col] = p
        heights[col] = row + 1
        if is_win(board, row, col, p):
            return WIN
        for c in range(COLS):
            if heights[c] < ROWS:
                return ONGOING
        return DRAW

    @jit
    def n_legal(heights):
        k = 0
        for c in range(COLS):
            if heights[c] < ROWS:
                k += 1
        return k

    @jit
    def nth_legal(heights, i):
        """Kolumna ``i``-tego legalnego ruchu (w kolejności rosnących kolumn)."""
        for c in range(COLS):
            if heights[c] < ROWS:
                if i == 0:
                    return c
                i -= 1
        return -1

    @jit
    def rand_below(k, states, tid):
        """Losowa liczba całkowita z [0, k)."""
        r = int32(uniform(states, tid) * float32(k))
        if r >= k:
            r = k - 1
        return r

    @jit
    def rollout(board, heights, p, states, tid):
        """Losowa rozgrywka do końca partii; ``p`` jest na ruchu.

        Modyfikuje ``board``/``heights`` (muszą być kopią roboczą).
        Zwraca zwycięzcę: 1, 2 albo 0 (remis).
        """
        while True:
            k = n_legal(heights)
            if k == 0:
                return 0
            col = nth_legal(heights, rand_below(k, states, tid))
            status = play(board, heights, col, p)
            if status == WIN:
                return p
            if status == DRAW:
                return 0
            p = 3 - p

    return SimpleNamespace(
        count_dir=count_dir,
        is_win=is_win,
        play=play,
        n_legal=n_legal,
        nth_legal=nth_legal,
        rand_below=rand_below,
        rollout=rollout,
    )


@njit
def _cpu_uniform(states, tid):
    return np.random.random()


@njit
def seed_cpu_rng(seed):
    """Ustawia ziarno generatora Numby (jest niezależny od ``np.random`` w Pythonie)."""
    np.random.seed(seed)


CPU = build_game(njit, _cpu_uniform)


class GameState:
    """Wygodna otoczka na stan gry po stronie Pythona (do rozgrywek i testów)."""

    def __init__(self):
        self.board = np.zeros(CELLS, dtype=np.int8)
        self.heights = np.zeros(COLS, dtype=np.int8)
        self.player = P1
        self.winner = None  # None - partia trwa, 0 - remis, 1/2 - zwycięzca
        self.history = []

    @classmethod
    def from_moves(cls, moves):
        state = cls()
        for col in moves:
            state.play(int(col))
        return state

    def copy(self):
        other = GameState()
        other.board = self.board.copy()
        other.heights = self.heights.copy()
        other.player = self.player
        other.winner = self.winner
        other.history = list(self.history)
        return other

    @property
    def done(self):
        return self.winner is not None

    def legal_moves(self):
        if self.done:
            return []
        return [c for c in range(COLS) if self.heights[c] < ROWS]

    def play(self, col):
        if self.done:
            raise ValueError("partia jest już zakończona")
        if not (0 <= col < COLS) or self.heights[col] >= ROWS:
            raise ValueError(f"nielegalny ruch: kolumna {col}")
        status = CPU.play(self.board, self.heights, col, self.player)
        self.history.append(col)
        if status == WIN:
            self.winner = self.player
        elif status == DRAW:
            self.winner = 0
        self.player = 3 - self.player
        return status

    def render(self):
        symbols = {EMPTY: ".", P1: "X", P2: "O"}
        lines = []
        for r in range(ROWS - 1, -1, -1):
            lines.append(" ".join(symbols[int(self.board[r * COLS + c])] for c in range(COLS)))
        lines.append(" ".join(str(c) for c in range(COLS)))
        return "\n".join(lines)

    def __repr__(self):
        return f"GameState(moves={''.join(map(str, self.history))!r}, player={self.player}, winner={self.winner})"
