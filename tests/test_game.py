"""Poprawność logiki Connect 4 (CPU i GPU) względem prostej implementacji wzorcowej."""

import random

import numpy as np
import pytest

from conftest import requires_gpu
from mcts_nc.game import CELLS, COLS, DRAW, ONGOING, ROWS, WIN, GameState


def reference_winner(board):
    """Wzorzec: pełne przeszukanie planszy w poszukiwaniu czwórki."""
    grid = np.asarray(board).reshape(ROWS, COLS)
    for r in range(ROWS):
        for c in range(COLS):
            p = grid[r, c]
            if p == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + k * dr, c + k * dc) for k in range(4)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS and grid[rr, cc] == p for rr, cc in cells):
                    return int(p)
    return 0


def random_game(rng):
    state = GameState()
    statuses = []
    while not state.done:
        statuses.append(state.play(rng.choice(state.legal_moves())))
    return state, statuses


@pytest.mark.parametrize(
    "moves, winner",
    [
        ([0, 0, 1, 1, 2, 2, 3], 1),                    # poziomo
        ([0, 1, 0, 1, 0, 1, 0], 1),                    # pionowo
        ([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3], 1),        # ukośnie /
        ([6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3], 1),        # ukośnie \
        ([6, 0, 6, 1, 5, 2, 6, 3], 2),                 # wygrywa gracz 2
    ],
)
def test_known_wins(moves, winner):
    state = GameState.from_moves(moves)
    assert state.winner == winner
    assert reference_winner(state.board) == winner


def test_heights_and_illegal_moves():
    state = GameState.from_moves([3] * 6)
    assert state.heights[3] == ROWS
    assert 3 not in state.legal_moves()
    with pytest.raises(ValueError):
        state.play(3)


def test_random_games_match_reference():
    rng = random.Random(123)
    draws = 0
    for _ in range(2000):
        state, statuses = random_game(rng)
        # przed ostatnim ruchem nikt nie wygrał
        assert all(s == ONGOING for s in statuses[:-1])
        ref = reference_winner(state.board)
        if statuses[-1] == WIN:
            assert ref == 3 - state.player  # ostatni ruch wykonał zwycięzca
        else:
            assert statuses[-1] == DRAW
            assert ref == 0 and len(state.history) == CELLS
            draws += 1
        assert int(np.count_nonzero(state.board)) == len(state.history)
    assert draws < 2000


@requires_gpu
def test_gpu_play_matches_cpu():
    """Te same sekwencje ruchów rozegrane funkcjami urządzenia dają te same statusy."""
    from numba import cuda, int8

    from mcts_nc.mcts_gpu import GG

    play = GG.play

    @cuda.jit
    def replay_kernel(moves, lengths, out_status, out_board):
        g = cuda.grid(1)
        if g < moves.shape[0]:
            board = cuda.local.array(CELLS, int8)
            heights = cuda.local.array(COLS, int8)
            for i in range(CELLS):
                board[i] = 0
            for i in range(COLS):
                heights[i] = 0
            p = 1
            for m in range(lengths[g]):
                out_status[g, m] = play(board, heights, moves[g, m], p)
                p = 3 - p
            for i in range(CELLS):
                out_board[g, i] = board[i]

    rng = random.Random(7)
    games = [random_game(rng) for _ in range(512)]
    moves = np.zeros((len(games), CELLS), dtype=np.int64)
    lengths = np.zeros(len(games), dtype=np.int64)
    for g, (state, _) in enumerate(games):
        moves[g, :len(state.history)] = state.history
        lengths[g] = len(state.history)
    d_status = cuda.to_device(np.full((len(games), CELLS), -1, dtype=np.int64))
    d_board = cuda.to_device(np.zeros((len(games), CELLS), dtype=np.int8))
    replay_kernel[(len(games) + 127) // 128, 128](cuda.to_device(moves), cuda.to_device(lengths),
                                                  d_status, d_board)
    out_status = d_status.copy_to_host()
    out_board = d_board.copy_to_host()
    for g, (state, statuses) in enumerate(games):
        assert list(out_status[g, :lengths[g]]) == statuses
        assert np.array_equal(out_board[g], state.board)
