"""MCTS na GPU w ``numba.cuda``.

Dwa warianty zrównoleglenia (oba trzymają drzewo w pamięci globalnej GPU
między kolejnymi uruchomieniami kernela, aż do końca wyszukiwania):

``variant="block"`` -- *root parallelization* + *leaf parallelization*
    Każdy blok CUDA buduje własne, niezależne drzewo (tablice ``[blok, węzeł]``).
    W każdej iteracji wątek 0 bloku wykonuje Selection i Expansion (stan liścia
    trafia do pamięci współdzielonej), następnie wszystkie ``threads`` wątków
    bloku wykonują równolegle po jednej symulacji z tego liścia, wyniki są
    sumowane redukcją w pamięci współdzielonej, a wątek 0 wykonuje
    Backpropagation. Na końcu statystyki dzieci korzeni są sumowane po drzewach.
    ``n_blocks=1`` daje czystą leaf parallelization, ``threads=1`` -- czystą
    root parallelization.

``variant="shared"`` -- *tree parallelization* z *virtual loss* (+ leaf)
    Wszystkie bloki współdzielą jedno drzewo. Wątek 0 bloku schodzi w dół
    drzewa, dodając atomowo ``threads`` wizyt (virtual loss -- do czasu powrotu
    wyników węzeł wygląda jak przegrany, więc inne bloki wybierają inne ścieżki).
    Rozwinięcie liścia rezerwuje węzeł przez ``atomic.cas`` (-1 -> -2) i
    alokuje dzieci atomowym licznikiem. Backpropagation dodaje atomowo wyniki.
    Pola struktury drzewa czytane są atomowo (L1 nie jest spójny między SM).

Selection/Expansion/Backpropagation wykonuje domyślnie cały warp 0 bloku
(``selection="warp"``: dzieci węzła oceniane równolegle, argmax przez
``shfl_down_sync``); ``selection="thread"`` to wersja jednowątkowa (wątek 0),
dająca identyczne drzewa -- służy do porównań i testów.

Limit czasu jest kontrolowany po stronie CPU: kernel wykonuje paczkę
``n_iters`` iteracji, a host dobiera rozmiar kolejnej paczki tak, by trwała
ok. ``launch_time`` sekund i nie przekroczyła pozostałego czasu.
"""

import math
import os
import time
import warnings

import numpy as np
from numba import cuda, float32, int8, int32
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32

from .common import DEFAULT_C, SearchResult, root_summary
from .game import CELLS, COLS, ROWS, GameState, build_game
from .tree import build_tree

# Symulator CUDA (NUMBA_ENABLE_CUDASIM=1) nie implementuje intrynsyków warpu (shfl/syncwarp).
SIMULATOR = os.environ.get("NUMBA_ENABLE_CUDASIM", "0") not in ("", "0")

MAX_TPB = 1024           # maksymalna liczba wątków w bloku (rozmiar bufora redukcji)
MAX_PATH = CELLS + 1     # korzeń + maksymalnie 42 ruchy
# visits i score są 64-bitowe: wspólne drzewo na V100 przekracza 2^31 symulacji na ruch
# już przy ~1 s (score to podwojona nagroda, więc przepełniał się jeszcze wcześniej)
BYTES_PER_NODE = 20      # first_child (int32) + visits (int64) + score (int64)

_device = cuda.jit(device=True)
GG = build_game(_device, xoroshiro128p_uniform_float32)
GT = build_tree(_device, GG)

_play = GG.play
_n_legal = GG.n_legal
_nth_legal = GG.nth_legal
_rand_below = GG.rand_below
_rollout = GG.rollout
_select_expand = GT.select_expand
_backprop = GT.backprop
_leaf_winner = GT.leaf_winner
_playout_value = GT.playout_value


# --------------------------------------------------------------------------
# Fragmenty wspólne obu kerneli
# --------------------------------------------------------------------------

@cuda.jit(device=True)
def _simulate_and_reduce(sh_board, sh_heights, sh_red, lboard, lheights, p, status,
                         t, nt, rng_states, gtid):
    """Każdy wątek: jedna symulacja z liścia; potem redukcja sumy w ``sh_red[0]``."""
    if status == 0:
        for i in range(CELLS):
            lboard[i] = sh_board[i]
        for i in range(COLS):
            lheights[i] = sh_heights[i]
        w = _rollout(lboard, lheights, p, rng_states, gtid)
    else:
        w = _leaf_winner(p, status)
    sh_red[t] = _playout_value(w)
    cuda.syncthreads()
    s = nt // 2  # nt jest potęgą dwójki
    while s > 0:
        if t < s:
            sh_red[t] += sh_red[t + s]
        cuda.syncthreads()
        s //= 2


@cuda.jit(device=True)
def _load_root(sh_board, sh_heights, root_board, root_heights, lane, nlanes):
    """Kopia stanu korzenia do pamięci współdzielonej (``nlanes`` wątków naraz)."""
    for i in range(lane, CELLS, nlanes):
        sh_board[i] = root_board[i]
    for i in range(lane, COLS, nlanes):
        sh_heights[i] = root_heights[i]


@cuda.jit(device=True)
def _lane_mask(nlanes):
    if nlanes >= 32:
        return int32(-1)  # 0xFFFFFFFF
    return int32((1 << nlanes) - 1)


# --------------------------------------------------------------------------
# Selection / Expansion / Backpropagation wykonywane przez cały warp
# --------------------------------------------------------------------------
# W wersji jednowątkowej (``tree.select_expand``) wątek 0 ocenia dzieci węzła po
# kolei, a każdy odczyt statystyk z pamięci globalnej to osobne oczekiwanie.
# Tutaj warp 0 bloku działa wspólnie: wątek ``lane < 7`` ocenia dziecko
# odpowiadające kolumnie ``lane`` (odczyty idą równolegle), a argmax UCB1
# liczony jest redukcją ``shfl_down_sync``. Remisy rozstrzyga niższa kolumna,
# więc wybór jest identyczny z wersją jednowątkową. Ruch wykonuje wątek 0 na
# planszy w pamięci współdzielonej. Backpropagation: wątek ``lane`` aktualizuje
# węzły ``path[lane], path[lane + 32], ...`` (różne węzły - brak konfliktów).

@cuda.jit(device=True)
def _warp_select_expand(board, heights, player, first_child, visits, score, n_nodes, tree,
                        capacity, c_explore, vl, path, info, rng_states, tid, lane, mask,
                        shared_tree):
    """Wynik (długość ścieżki, gracz na ruchu w liściu, status) trafia do ``info[0..2]``.

    ``shared_tree`` -- drzewo współdzielone przez bloki: odczyty atomowe,
    rezerwacja rozwinięcia przez ``cas`` i virtual loss ``vl``.
    """
    node = 0
    p = player
    length = 1
    if lane == 0:
        path[0] = 0
        if shared_tree:
            cuda.atomic.add(visits, 0, vl)
    while True:
        fc = 0
        if lane == 0:
            if shared_tree:
                fc = cuda.atomic.add(first_child, node, 0)
            else:
                fc = first_child[node]
        fc = cuda.shfl_sync(mask, fc, 0)

        if fc < 0:
            # ---- Expansion (wątek 0) albo liść bez rozwinięcia
            if lane == 0:
                leaf_here = False
                if shared_tree:
                    if fc != -1:
                        leaf_here = True
                    elif cuda.atomic.cas(first_child, node, int32(-1), int32(-2)) != -1:
                        leaf_here = True
                if not leaf_here:
                    k = _n_legal(heights)
                    if shared_tree:
                        start = cuda.atomic.add(n_nodes, tree, int32(k))
                    else:
                        start = n_nodes[tree]
                    if start + k > capacity:
                        leaf_here = True
                    else:
                        if shared_tree:
                            cuda.threadfence()
                            cuda.atomic.exch(first_child, node, int32(start))
                        else:
                            n_nodes[tree] = start + k
                            for j in range(k):
                                first_child[start + j] = -1
                                visits[start + j] = 0
                                score[start + j] = 0
                            first_child[node] = start
                        r = _rand_below(k, rng_states, tid)
                        ch = start + r
                        if shared_tree:
                            cuda.atomic.add(visits, ch, vl)
                        st = _play(board, heights, _nth_legal(heights, r), p)
                        path[length] = ch
                        info[0] = length + 1
                        info[1] = 3 - p
                        info[2] = st
                if leaf_here:
                    info[0] = length
                    info[1] = p
                    info[2] = 0
            cuda.syncwarp(mask)
            return

        # ---- Selection: równoległa ocena dzieci (UCB1)
        pv = 0
        if lane == 0:
            if shared_tree:
                pv = cuda.atomic.add(visits, node, 0)
            else:
                pv = visits[node]
        pv = cuda.shfl_sync(mask, pv, 0)
        log_n = math.log(float32(pv if pv > 1 else 1))
        val = float32(-3.0e38)
        ch = -1
        if lane < COLS:
            if heights[lane] < ROWS:
                i = 0
                for cc in range(lane):
                    if heights[cc] < ROWS:
                        i += 1
                ch = fc + i
                if shared_tree:
                    n = cuda.atomic.add(visits, ch, 0)
                else:
                    n = visits[ch]
                if n == 0:
                    val = float32(1.0e30)
                else:
                    if shared_tree:
                        sc = cuda.atomic.add(score, ch, 0)
                    else:
                        sc = score[ch]
                    nf = float32(n)
                    val = float32(sc) / (float32(2.0) * nf) + c_explore * math.sqrt(log_n / nf)
        best_val = val
        best_lane = lane
        off = 4
        while off > 0:
            ov = cuda.shfl_down_sync(mask, best_val, off)
            ol = cuda.shfl_down_sync(mask, best_lane, off)
            if ov > best_val or (ov == best_val and ol < best_lane):
                best_val = ov
                best_lane = ol
            off //= 2
        col = cuda.shfl_sync(mask, best_lane, 0)
        ch = cuda.shfl_sync(mask, ch, col)

        status = 0
        if lane == 0:
            if shared_tree:
                cuda.atomic.add(visits, ch, vl)
            status = _play(board, heights, col, p)
            path[length] = ch
        cuda.syncwarp(mask)  # nowa plansza w pamięci współdzielonej widoczna dla całego warpu
        status = cuda.shfl_sync(mask, status, 0)
        length += 1
        p = 3 - p
        if status != 0:
            if lane == 0:
                info[0] = length
                info[1] = p
                info[2] = status
            cuda.syncwarp(mask)
            return
        node = ch


@cuda.jit(device=True)
def _warp_backprop(path, length, leaf_mover, n, s1, visits, score, lane, nlanes, shared_tree):
    i = lane
    while i < length:
        node = path[i]
        mover = leaf_mover if (length - 1 - i) % 2 == 0 else 3 - leaf_mover
        v = s1 if mover == 1 else 2 * n - s1
        if shared_tree:
            cuda.atomic.add(score, node, int32(v))  # wizyty dodano przy schodzeniu
        else:
            visits[node] += n
            score[node] += v
        i += nlanes


# --------------------------------------------------------------------------
# Wariant "block": niezależne drzewo w każdym bloku
# --------------------------------------------------------------------------

@cuda.jit
def _k_reset_block(first_child, visits, score, n_nodes):
    b = cuda.grid(1)
    if b < n_nodes.shape[0]:
        first_child[b, 0] = -1
        visits[b, 0] = 0
        score[b, 0] = 0
        n_nodes[b] = 1


@cuda.jit
def _k_block_trees(root_board, root_heights, player, first_child, visits, score, n_nodes,
                   capacity, n_iters, c_explore, rng_states, warp_sel):
    b = cuda.blockIdx.x
    t = cuda.threadIdx.x
    nt = cuda.blockDim.x
    gtid = b * nt + t

    sh_board = cuda.shared.array(CELLS, int8)
    sh_heights = cuda.shared.array(COLS, int8)
    sh_path = cuda.shared.array(MAX_PATH, int32)
    sh_info = cuda.shared.array(3, int32)
    sh_red = cuda.shared.array(MAX_TPB, int32)
    lboard = cuda.local.array(CELLS, int8)
    lheights = cuda.local.array(COLS, int8)

    fc_b = first_child[b]
    vis_b = visits[b]
    sc_b = score[b]
    c = float32(c_explore)
    nlanes = nt if nt < 32 else 32
    mask = _lane_mask(nlanes)
    use_warp = warp_sel != 0 and nt >= 8

    for _it in range(n_iters):
        if use_warp:
            if t < nlanes:
                _load_root(sh_board, sh_heights, root_board, root_heights, t, nlanes)
                cuda.syncwarp(mask)
                _warp_select_expand(sh_board, sh_heights, player, fc_b, vis_b, sc_b, n_nodes, b,
                                    capacity, c, int32(0), sh_path, sh_info, rng_states, gtid,
                                    t, mask, False)
        elif t == 0:
            _load_root(sh_board, sh_heights, root_board, root_heights, 0, 1)
            length, p0, st0 = _select_expand(sh_board, sh_heights, player, fc_b, vis_b, sc_b,
                                             n_nodes, b, capacity, c, sh_path, rng_states, gtid)
            sh_info[0] = length
            sh_info[1] = p0
            sh_info[2] = st0
        cuda.syncthreads()
        p = sh_info[1]
        _simulate_and_reduce(sh_board, sh_heights, sh_red, lboard, lheights, p, sh_info[2],
                             t, nt, rng_states, gtid)
        if use_warp:
            if t < nlanes:
                _warp_backprop(sh_path, sh_info[0], 3 - p, nt, sh_red[0], vis_b, sc_b,
                               t, nlanes, False)
        elif t == 0:
            _backprop(sh_path, sh_info[0], 3 - p, nt, sh_red[0], vis_b, sc_b)
        cuda.syncthreads()


@cuda.jit
def _k_root_block(root_heights, first_child, visits, score, out_v, out_s):
    """Statystyki dzieci korzenia każdego drzewa; kolumna COLS = wizyty korzenia."""
    b = cuda.grid(1)
    if b < first_child.shape[0]:
        fc = first_child[b, 0]
        i = 0
        for c in range(COLS):
            out_v[b, c] = 0
            out_s[b, c] = 0
            if root_heights[c] < ROWS:
                if fc >= 0:
                    out_v[b, c] = visits[b, fc + i]
                    out_s[b, c] = score[b, fc + i]
                i += 1
        out_v[b, COLS] = visits[b, 0]
        out_s[b, COLS] = score[b, 0]


# --------------------------------------------------------------------------
# Wariant "shared": jedno drzewo, atomowe operacje i virtual loss
# --------------------------------------------------------------------------

@cuda.jit(device=True)
def _aread(arr, i):
    """Spójny odczyt z pamięci globalnej (przez L2) zapisywanej przez inne bloki."""
    return cuda.atomic.add(arr, i, 0)


@cuda.jit(device=True)
def _best_child_shared(fc, heights, parent_visits, visits, score, c_explore):
    log_n = math.log(float32(parent_visits if parent_visits > 1 else 1))
    best_ch = -1
    best_col = -1
    best_val = float32(-1.0e30)
    i = 0
    for col in range(COLS):
        if heights[col] < ROWS:
            ch = fc + i
            i += 1
            n = _aread(visits, ch)
            if n == 0:
                return ch, col
            nf = float32(n)
            val = float32(_aread(score, ch)) / (float32(2.0) * nf) + c_explore * math.sqrt(log_n / nf)
            if val > best_val:
                best_val = val
                best_ch = ch
                best_col = col
    return best_ch, best_col


@cuda.jit(device=True)
def _select_expand_shared(board, heights, player, first_child, visits, score, n_nodes,
                          capacity, c_explore, vl, path, rng_states, tid):
    """Jak ``tree.select_expand``, ale na współdzielonym drzewie z virtual loss.

    ``first_child``: -1 nierozwinięty, -2 rozwijany przez inny blok (albo brak
    pamięci) -- wtedy węzeł jest traktowany jako liść, >= 0 rozwinięty.
    """
    node = 0
    p = player
    path[0] = 0
    length = 1
    cuda.atomic.add(visits, 0, vl)
    while True:
        fc = _aread(first_child, node)
        expanded = False
        if fc >= 0:
            ch, col = _best_child_shared(fc, heights, _aread(visits, node), visits, score, c_explore)
        else:
            if fc != -1:
                return length, p, 0
            if cuda.atomic.cas(first_child, node, int32(-1), int32(-2)) != -1:
                return length, p, 0  # inny blok właśnie rozwija ten węzeł
            k = _n_legal(heights)
            start = cuda.atomic.add(n_nodes, 0, int32(k))
            if start + k > capacity:
                return length, p, 0  # brak pamięci: węzeł zostaje liściem (-2)
            # dzieci są już wyzerowane (reset przed wyszukiwaniem)
            cuda.threadfence()
            cuda.atomic.exch(first_child, node, int32(start))
            r = _rand_below(k, rng_states, tid)
            ch = start + r
            col = _nth_legal(heights, r)
            expanded = True
        cuda.atomic.add(visits, ch, vl)
        status = _play(board, heights, col, p)
        path[length] = ch
        length += 1
        p = 3 - p
        if status != 0 or expanded:
            return length, p, status
        node = ch


@cuda.jit(device=True)
def _backprop_shared(path, length, leaf_mover, n, s1, score):
    """Wizyty dodano już przy schodzeniu (virtual loss) - tu tylko nagrody."""
    mover = leaf_mover
    for i in range(length - 1, -1, -1):
        node = path[i]
        if mover == 1:
            cuda.atomic.add(score, node, int32(s1))
        else:
            cuda.atomic.add(score, node, int32(2 * n - s1))
        mover = 3 - mover


@cuda.jit
def _k_reset_shared(first_child, visits, score, n_nodes, upto, k_root):
    """Zeruje używaną część drzewa i od razu rozwija korzeń (dzieci 1..k_root).

    Bez wstępnego rozwinięcia korzenia w pierwszej iteracji tylko jeden blok
    wygrałby ``cas`` na korzeniu, a pozostałe symulowałyby z samego korzenia.
    """
    i = cuda.grid(1)
    if i < upto:
        first_child[i] = -1
        visits[i] = 0
        score[i] = 0
    if i == 0:
        n_nodes[0] = 1 + k_root
        if k_root > 0:
            first_child[0] = 1


@cuda.jit
def _k_shared_tree(root_board, root_heights, player, first_child, visits, score, n_nodes,
                   capacity, n_iters, c_explore, rng_states, warp_sel):
    b = cuda.blockIdx.x
    t = cuda.threadIdx.x
    nt = cuda.blockDim.x
    gtid = b * nt + t

    sh_board = cuda.shared.array(CELLS, int8)
    sh_heights = cuda.shared.array(COLS, int8)
    sh_path = cuda.shared.array(MAX_PATH, int32)
    sh_info = cuda.shared.array(3, int32)
    sh_red = cuda.shared.array(MAX_TPB, int32)
    lboard = cuda.local.array(CELLS, int8)
    lheights = cuda.local.array(COLS, int8)
    c = float32(c_explore)
    nlanes = nt if nt < 32 else 32
    mask = _lane_mask(nlanes)
    use_warp = warp_sel != 0 and nt >= 8

    for _it in range(n_iters):
        if use_warp:
            if t < nlanes:
                _load_root(sh_board, sh_heights, root_board, root_heights, t, nlanes)
                cuda.syncwarp(mask)
                _warp_select_expand(sh_board, sh_heights, player, first_child, visits, score,
                                    n_nodes, 0, capacity, c, int32(nt), sh_path, sh_info,
                                    rng_states, gtid, t, mask, True)
        elif t == 0:
            _load_root(sh_board, sh_heights, root_board, root_heights, 0, 1)
            length, p0, st0 = _select_expand_shared(sh_board, sh_heights, player, first_child,
                                                    visits, score, n_nodes, capacity, c,
                                                    int32(nt), sh_path, rng_states, gtid)
            sh_info[0] = length
            sh_info[1] = p0
            sh_info[2] = st0
        cuda.syncthreads()
        p = sh_info[1]
        _simulate_and_reduce(sh_board, sh_heights, sh_red, lboard, lheights, p, sh_info[2],
                             t, nt, rng_states, gtid)
        if use_warp:
            if t < nlanes:
                _warp_backprop(sh_path, sh_info[0], 3 - p, nt, sh_red[0], visits, score,
                               t, nlanes, True)
        elif t == 0:
            _backprop_shared(sh_path, sh_info[0], 3 - p, nt, sh_red[0], score)
        cuda.syncthreads()


@cuda.jit
def _k_root_shared(root_heights, first_child, visits, score, out_v, out_s):
    if cuda.grid(1) == 0:
        fc = first_child[0]
        i = 0
        for c in range(COLS):
            out_v[0, c] = 0
            out_s[0, c] = 0
            if root_heights[c] < ROWS:
                if fc >= 0:
                    out_v[0, c] = visits[fc + i]
                    out_s[0, c] = score[fc + i]
                i += 1
        out_v[0, COLS] = visits[0]
        out_s[0, COLS] = score[0]


# --------------------------------------------------------------------------
# Strona hosta
# --------------------------------------------------------------------------

def _quiet():
    """Wycisza ostrzeżenia Numby o małej siatce (celowe przy małych konfiguracjach)."""
    warnings.filterwarnings("ignore", message=".*Grid size")


def gpu_available():
    try:
        return cuda.is_available()
    except Exception:  # pragma: no cover - brak sterownika / bibliotek
        return False


def _is_pow2(x):
    return x >= 1 and (x & (x - 1)) == 0


class MCTSGPU:
    """MCTS na GPU; ``variant`` = ``"block"`` (root+leaf) albo ``"shared"`` (tree+leaf)."""

    def __init__(self, variant="block", n_blocks=128, threads=64, c_explore=DEFAULT_C,
                 max_nodes=None, mem_budget_mb=2048, seed=0, launch_time=0.02, selection="warp"):
        if variant not in ("block", "shared"):
            raise ValueError("variant musi być 'block' albo 'shared'")
        if selection not in ("warp", "thread"):
            raise ValueError("selection musi być 'warp' albo 'thread'")
        if not _is_pow2(int(threads)) or threads > MAX_TPB:
            raise ValueError("threads musi być potęgą dwójki z zakresu 1..1024")
        self.variant = variant
        self.n_blocks = int(n_blocks)
        self.threads = int(threads)
        self.c_explore = float(c_explore)
        self.seed = int(seed)
        self.launch_time = float(launch_time)
        # selekcja warpem wymaga >= 8 wątków w bloku (i prawdziwego GPU); inaczej -- wątek 0
        self.selection = selection if self.threads >= 8 and not SIMULATOR else "thread"
        budget = int(mem_budget_mb) * 1024 * 1024

        if variant == "block":
            per_tree = budget // (BYTES_PER_NODE * self.n_blocks)
            self.capacity = int(max_nodes) if max_nodes else int(min(per_tree, 1 << 22))
            shape = (self.n_blocks, self.capacity)
            self.n_nodes = cuda.to_device(np.zeros(self.n_blocks, dtype=np.int32))
            n_out = self.n_blocks
        else:
            self.capacity = int(max_nodes) if max_nodes else int(min(budget // BYTES_PER_NODE, 1 << 28))
            shape = (self.capacity,)
            self.n_nodes = cuda.to_device(np.zeros(1, dtype=np.int32))
            n_out = 1
        if self.capacity < 64:
            raise ValueError("za mało pamięci na drzewo - zwiększ mem_budget_mb")

        self.first_child = cuda.device_array(shape, dtype=np.int32)
        self.visits = cuda.device_array(shape, dtype=np.int64)
        self.score = cuda.device_array(shape, dtype=np.int64)
        self.rng_states = create_xoroshiro128p_states(self.n_blocks * self.threads, seed=self.seed)
        self.d_board = cuda.device_array(CELLS, dtype=np.int8)
        self.d_heights = cuda.device_array(COLS, dtype=np.int8)
        self.d_out_v = cuda.device_array((n_out, COLS + 1), dtype=np.int64)
        self.d_out_s = cuda.device_array((n_out, COLS + 1), dtype=np.int64)
        self._used = self.capacity  # przy pierwszym resecie zerujemy całe drzewo ("shared")
        self._reset()

    @property
    def label(self):
        suffix = "" if self.selection == "warp" or self.threads < 8 else "_seq"
        return f"gpu_{self.variant}_b{self.n_blocks}_t{self.threads}{suffix}"

    # -- kernele ----------------------------------------------------------

    def _reset(self, k_root=0):
        with warnings.catch_warnings():
            _quiet()
            if self.variant == "block":
                tpb = 128
                _k_reset_block[(self.n_blocks + tpb - 1) // tpb, tpb](
                    self.first_child, self.visits, self.score, self.n_nodes)
            else:
                # sloty powyżej _used nie były zapisywane od ostatniego zerowania
                upto = int(min(max(self._used, 1 + COLS), self.capacity))
                tpb = 256
                _k_reset_shared[max(1, (upto + tpb - 1) // tpb), tpb](
                    self.first_child, self.visits, self.score, self.n_nodes, upto, int(k_root))

    def _launch(self, player, n_iters):
        kernel = _k_block_trees if self.variant == "block" else _k_shared_tree
        with warnings.catch_warnings():
            _quiet()
            kernel[self.n_blocks, self.threads](
                self.d_board, self.d_heights, player, self.first_child, self.visits, self.score,
                self.n_nodes, self.capacity, n_iters, self.c_explore, self.rng_states,
                1 if self.selection == "warp" else 0)

    def _gather(self):
        with warnings.catch_warnings():
            _quiet()
            if self.variant == "block":
                tpb = 128
                _k_root_block[(self.n_blocks + tpb - 1) // tpb, tpb](
                    self.d_heights, self.first_child, self.visits, self.score,
                    self.d_out_v, self.d_out_s)
            else:
                _k_root_shared[1, 1](self.d_heights, self.first_child, self.visits, self.score,
                                     self.d_out_v, self.d_out_s)
        out_v = self.d_out_v.copy_to_host().astype(np.int64)
        out_s = self.d_out_s.copy_to_host().astype(np.int64)
        nodes = self.n_nodes.copy_to_host().astype(np.int64)
        return out_v, out_s, nodes

    # -- API ----------------------------------------------------------------

    def warmup(self):
        """Kompilacja JIT wszystkich kerneli przed pomiarami."""
        state = GameState()
        self.search(state.board, state.heights, state.player, n_simulations=1)
        self.search(state.board, state.heights, state.player, time_limit=0.02)

    def search(self, board, heights, player, n_simulations=None, time_limit=None):
        if (n_simulations is None) == (time_limit is None):
            raise ValueError("podaj dokładnie jedno: n_simulations albo time_limit")
        board = np.ascontiguousarray(board, dtype=np.int8)
        heights = np.ascontiguousarray(heights, dtype=np.int8)
        player = int(player)
        per_iter_playouts = self.n_blocks * self.threads

        start = time.perf_counter()
        self.d_board.copy_to_device(board)
        self.d_heights.copy_to_device(heights)
        self._reset(k_root=int(np.count_nonzero(heights < ROWS)))

        total_iters = None
        deadline = None
        if n_simulations is not None:
            total_iters = max(1, math.ceil(int(n_simulations) / per_iter_playouts))
        else:
            deadline = start + float(time_limit)

        iters = 0       # iteracje na blok
        launches = 0
        batch = 1
        while True:
            if total_iters is not None:
                batch = min(batch, total_iters - iters)
            t0 = time.perf_counter()
            self._launch(player, batch)
            cuda.synchronize()
            t1 = time.perf_counter()
            iters += batch
            launches += 1
            per_iter = max((t1 - t0) / batch, 1e-9)
            if total_iters is not None:
                if iters >= total_iters:
                    break
                target = self.launch_time
            else:
                remaining = deadline - t1
                if remaining < per_iter:
                    break
                target = min(self.launch_time, 0.9 * remaining)
            batch = max(1, min(int(target / per_iter), 16 * batch))

        out_v, out_s, nodes = self._gather()
        visits = out_v[:, :COLS].sum(axis=0)
        score = out_s[:, :COLS].sum(axis=0)
        move, visits, q = root_summary(heights, visits, score)
        elapsed = time.perf_counter() - start

        self._used = int(nodes.max()) if self.variant == "shared" else self.capacity
        playouts = iters * per_iter_playouts
        root_visits = int(out_v[:, COLS].sum())
        return SearchResult(
            move=int(move), visits=visits, q=q, playouts=int(playouts),
            iterations=int(iters * self.n_blocks),
            nodes=int(np.minimum(nodes, self.capacity).sum()), elapsed=elapsed,
            extra={"launches": launches, "root_visits": root_visits,
                   "iters_per_block": int(iters)},
        )
