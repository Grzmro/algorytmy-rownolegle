"""Płaskie drzewo MCTS i wspólne kroki algorytmu (Selection, Expansion, Backpropagation).

Drzewo to trzy tablice indeksowane numerem węzła (20 B na węzeł):

* ``first_child[n]`` (int32) -- indeks pierwszego dziecka albo -1 (węzeł nierozwinięty).
  Dzieci węzła zajmują ciągły blok ``first_child[n] .. first_child[n] + k - 1``,
  po jednym dla każdego legalnego ruchu, w kolejności rosnących kolumn.
  Ruch prowadzący do ``i``-tego dziecka to więc ``i``-ta legalna kolumna
  w stanie węzła -- nie trzeba go zapisywać.
* ``visits[n]`` (int64) -- liczba symulacji (playoutów) przechodzących przez węzeł.
* ``score[n]`` (int64) -- podwojona suma nagród z perspektywy gracza, który
  wykonał ruch prowadzący do węzła (wygrana = 2, remis = 1, porażka = 0);
  liczby całkowite są dokładne i dają się dodawać atomowo na GPU.
  64 bity są konieczne: na V100 wspólne drzewo przekracza 2^31 symulacji na ruch.

Węzeł 0 to korzeń. Stan planszy w węźle nie jest przechowywany: Selection
odtwarza go, wykonując ruchy od korzenia na roboczej kopii planszy, a ścieżkę
zapisuje w buforze ``path`` (Backpropagation idzie po niej w górę, więc nie
potrzeba wskaźników do rodzica).

Funkcje są budowane przez :func:`build_tree` dla CPU i GPU z tego samego
źródła, tak jak prymitywy gry.
"""

import math
from types import SimpleNamespace

from numba import float32

from .game import COLS, ROWS, WIN, DRAW


def build_tree(jit, g):
    """``g`` to przestrzeń nazw zwrócona przez ``build_game`` dla tego samego celu."""
    play = g.play
    n_legal = g.n_legal
    nth_legal = g.nth_legal
    rand_below = g.rand_below

    @jit
    def best_child(fc, heights, parent_visits, visits, score, c_explore):
        """UCB1 po dzieciach węzła. Zwraca (indeks dziecka, kolumna ruchu).

        Nieodwiedzone dziecko ma wartość nieskończoną, więc wybieramy je od razu.
        """
        log_n = math.log(float32(parent_visits if parent_visits > 1 else 1))
        best_ch = -1
        best_col = -1
        best_val = float32(-1.0e30)
        i = 0
        for col in range(COLS):
            if heights[col] < ROWS:
                ch = fc + i
                i += 1
                n = visits[ch]
                if n == 0:
                    return ch, col
                nf = float32(n)
                val = float32(score[ch]) / (float32(2.0) * nf) + c_explore * math.sqrt(log_n / nf)
                if val > best_val:
                    best_val = val
                    best_ch = ch
                    best_col = col
        return best_ch, best_col

    @jit
    def select_expand(board, heights, player, first_child, visits, score,
                      n_nodes, tree, capacity, c_explore, path, states, tid):
        """Selection (UCB1) + Expansion od korzenia do liścia.

        ``board``/``heights`` -- kopia robocza stanu korzenia; po powrocie zawiera
        stan liścia. ``n_nodes[tree]`` to licznik zajętych węzłów tego drzewa.
        Rozwinięcie tworzy naraz wszystkie dzieci liścia i schodzi do losowego z nich.
        Gdy zabraknie miejsca (``capacity``), symulacja startuje z samego liścia.

        Zwraca (długość ścieżki, gracz na ruchu w liściu, status liścia).
        """
        node = 0
        p = player
        path[0] = 0
        length = 1
        while True:
            fc = first_child[node]
            expanded = False
            if fc < 0:
                k = n_legal(heights)
                start = n_nodes[tree]
                if start + k > capacity:
                    return length, p, 0
                n_nodes[tree] = start + k
                for j in range(k):
                    first_child[start + j] = -1
                    visits[start + j] = 0
                    score[start + j] = 0
                first_child[node] = start
                r = rand_below(k, states, tid)
                ch = start + r
                col = nth_legal(heights, r)
                expanded = True
            else:
                ch, col = best_child(fc, heights, visits[node], visits, score, c_explore)
            status = play(board, heights, col, p)
            path[length] = ch
            length += 1
            p = 3 - p
            if status != 0 or expanded:
                return length, p, status
            node = ch

    @jit
    def leaf_winner(p, status):
        """Zwycięzca w liściu terminalnym (``p`` jest na ruchu, więc wygrał 3 - p)."""
        if status == WIN:
            return 3 - p
        return 0

    @jit
    def playout_value(winner):
        """Kodowanie wyniku symulacji: 2 - wygrał gracz 1, 1 - remis, 0 - wygrał gracz 2."""
        if winner == 1:
            return 2
        if winner == 0:
            return 1
        return 0

    @jit
    def backprop(path, length, leaf_mover, n, s1, visits, score):
        """Backpropagation ``n`` symulacji o łącznej wartości ``s1`` (suma ``playout_value``).

        ``leaf_mover`` to gracz, który wykonał ruch prowadzący do liścia.
        Dla gracza 1 wynik to ``s1``, dla gracza 2: ``2n - s1``.
        """
        mover = leaf_mover
        for i in range(length - 1, -1, -1):
            node = path[i]
            visits[node] += n
            if mover == 1:
                score[node] += s1
            else:
                score[node] += 2 * n - s1
            mover = 3 - mover

    return SimpleNamespace(
        best_child=best_child,
        select_expand=select_expand,
        leaf_winner=leaf_winner,
        playout_value=playout_value,
        backprop=backprop,
    )


__all__ = ["build_tree", "WIN", "DRAW"]
