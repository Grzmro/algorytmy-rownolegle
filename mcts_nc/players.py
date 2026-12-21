"""Gracze, rozgrywka pojedynczej partii i serie meczów."""

import math
import random
from dataclasses import dataclass, field

from .game import GameState


class RandomPlayer:
    def __init__(self, seed=None, name="random"):
        self.rng = random.Random(seed)
        self.name = name
        self.last = None

    def choose(self, state):
        return self.rng.choice(state.legal_moves())


class MCTSPlayer:
    """Otoczka na silnik MCTS z ustalonym budżetem: liczba symulacji albo czas na ruch."""

    def __init__(self, engine, n_simulations=None, time_limit=None, name=None):
        if (n_simulations is None) == (time_limit is None):
            raise ValueError("podaj dokładnie jedno: n_simulations albo time_limit")
        self.engine = engine
        self.n_simulations = n_simulations
        self.time_limit = time_limit
        self.name = name or engine.label
        self.last = None
        self.history = []

    def choose(self, state):
        result = self.engine.search(state.board, state.heights, state.player,
                                    n_simulations=self.n_simulations, time_limit=self.time_limit)
        self.last = result
        self.history.append(result)
        return result.move


class HumanPlayer:
    name = "human"

    def __init__(self):
        self.last = None

    def choose(self, state):
        legal = state.legal_moves()
        while True:
            raw = input(f"Twój ruch {legal}: ").strip()
            if raw.isdigit() and int(raw) in legal:
                return int(raw)
            print("Niepoprawna kolumna.")


def play_game(player1, player2, state=None, verbose=False):
    """Rozgrywa partię; ``player1`` gra jako X (gracz 1). Zwraca końcowy ``GameState``."""
    state = GameState() if state is None else state.copy()
    players = {1: player1, 2: player2}
    while not state.done:
        mover = players[state.player]
        col = mover.choose(state)
        state.play(col)
        if verbose:
            info = ""
            last = getattr(mover, "last", None)
            if last is not None:
                info = (f"  [{last.playouts:,} sym., {last.elapsed * 1000:.0f} ms, "
                        f"{last.playouts_per_sec:,.0f} sym./s]")
            print(f"{mover.name} -> {col}{info}")
            print(state.render(), end="\n\n")
    return state


@dataclass
class MatchStats:
    name_a: str
    name_b: str
    wins_a: int = 0
    wins_b: int = 0
    draws: int = 0
    games: list = field(default_factory=list)

    @property
    def n(self):
        return self.wins_a + self.wins_b + self.draws

    @property
    def score_a(self):
        """Wynik gracza A (wygrana = 1, remis = 0.5)."""
        return (self.wins_a + 0.5 * self.draws) / self.n if self.n else float("nan")

    def wilson(self, z=1.96):
        """95% przedział Wilsona dla wyniku gracza A."""
        n = self.n
        if n == 0:
            return float("nan"), float("nan")
        p = self.score_a
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        # przycięcie do [0, 1] (błąd zaokrągleń przy p = 0 lub 1 dawał "-0.000")
        return max(0.0, centre - half), min(1.0, centre + half)

    def __str__(self):
        lo, hi = self.wilson()
        return (f"{self.name_a} vs {self.name_b}: {self.wins_a}W / {self.draws}R / {self.wins_b}P "
                f"(wynik A = {self.score_a:.3f}, 95% CI [{lo:.3f}, {hi:.3f}])")


def play_match(player_a, player_b, n_games, openings=None, callback=None):
    """Seria partii A vs B; kolejność zmienia się co partię (A zaczyna w parzystych).

    ``openings`` -- opcjonalna lista sekwencji ruchów otwarcia (każde grane
    dwa razy, z zamianą stron), co zwiększa różnorodność partii.
    """
    stats = MatchStats(player_a.name, player_b.name)
    for g in range(n_games):
        start = GameState()
        if openings:
            start = GameState.from_moves(openings[(g // 2) % len(openings)])
        a_first = g % 2 == 0
        p1, p2 = (player_a, player_b) if a_first else (player_b, player_a)
        final = play_game(p1, p2, state=start)
        a_id = 1 if a_first else 2
        if final.winner == 0:
            stats.draws += 1
            outcome = "draw"
        elif final.winner == a_id:
            stats.wins_a += 1
            outcome = "A"
        else:
            stats.wins_b += 1
            outcome = "B"
        stats.games.append({"game": g, "a_first": a_first, "outcome": outcome,
                            "moves": "".join(map(str, final.history))})
        if callback is not None:
            callback(g, stats)
    return stats
