"""Elementy wspólne dla silników MCTS: wynik wyszukiwania i wybór ruchu."""

import math
from dataclasses import dataclass, field

import numpy as np

from .game import COLS, ROWS

DEFAULT_C = math.sqrt(2.0)


@dataclass
class SearchResult:
    move: int                 # wybrany ruch (kolumna)
    visits: np.ndarray        # int64[7]  - wizyty dzieci korzenia (zsumowane po drzewach)
    q: np.ndarray             # float[7]  - średnia nagroda gracza na ruchu (nan: brak wizyt)
    playouts: int             # liczba wykonanych symulacji (rolloutów)
    iterations: int           # liczba iteracji MCTS (łącznie po wszystkich drzewach)
    nodes: int                # liczba zaalokowanych węzłów drzewa (łącznie)
    elapsed: float            # czas wyszukiwania [s] (z transferami i synchronizacją)
    extra: dict = field(default_factory=dict)

    @property
    def playouts_per_sec(self):
        return self.playouts / self.elapsed if self.elapsed > 0 else float("nan")


def root_summary(heights, visits, score2):
    """Wybór ruchu: dziecko korzenia o największej liczbie wizyt ("robust child").

    Remisy w wizytach rozstrzyga wyższa średnia nagroda, a potem niższa kolumna.
    """
    visits = np.asarray(visits, dtype=np.int64)
    score2 = np.asarray(score2, dtype=np.int64)
    q = np.full(COLS, np.nan)
    mask = visits > 0
    q[mask] = score2[mask] / (2.0 * visits[mask])
    legal = [c for c in range(COLS) if heights[c] < ROWS]
    move = max(legal, key=lambda c: (visits[c], -1.0 if np.isnan(q[c]) else q[c], -c))
    return move, visits, q
