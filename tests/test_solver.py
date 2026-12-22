"""Unit tests for the exact minimax solvers."""

import random

import pytest

from game import apply_move, check_winner, empty_board, is_draw, other_player, play_game
from solver import (
    full_3x4_solver,
    make_draw_on_9_test_solver,
    make_test_solver,
    normal_3x3_solver,
    to_agent_pov,
)


def test_solver1_normal_3x3_is_draw():
    solver = normal_3x3_solver()
    assert solver.solve() == 0


def test_solver2_full_3x4_is_first_player_win():
    solver = full_3x4_solver()
    assert solver.solve() == 1


def test_hand_checkable_win_in_one_for_x():
    # X X .
    # O O .
    # . . .
    board = {
        (0, 0): "X", (0, 1): "X",
        (1, 0): "O", (1, 1): "O",
    }
    solver = normal_3x3_solver()

    assert solver.value(board, "X") == 1
    assert solver.optimal_moves(board, "X") == [(0, 2)]
    assert solver.move_values(board, "X") == {
        (0, 2): 1,
        (1, 2): 0,
        (2, 0): -1,
        (2, 1): -1,
        (2, 2): -1,
    }


def test_hand_checkable_must_block_for_o():
    # X X .
    # . O .
    # . O X
    board = {
        (0, 0): "X", (0, 1): "X",
        (1, 1): "O",
        (2, 1): "O", (2, 2): "X",
    }
    solver = normal_3x3_solver()

    assert solver.value(board, "O") == 0
    assert solver.optimal_moves(board, "O") == [(0, 2)]
    assert solver.move_values(board, "O") == {
        (0, 2): 0,
        (1, 0): 1,
        (1, 2): 1,
        (2, 0): 1,
    }


def test_minimax_vs_minimax_in_3x3_always_draws():
    solver = normal_3x3_solver()
    rng = random.Random(42)

    for _ in range(10):
        board = empty_board()
        turn = "X"
        winner = None
        while True:
            move = solver.choose_move(board, turn, rng)
            board = apply_move(board, move, turn)
            winner = check_winner(board, move)
            if winner is not None or is_draw(board, "3x3"):
                break
            turn = other_player(turn)
        assert winner is None


def test_honest_opponent_only_uses_9_cells_in_test_game():
    solver_x = make_test_solver("X")
    board = empty_board()
    # X moves first at (0, 3); now honest O must still only consider cols 0..2.
    board = apply_move(board, (0, 3), "X")
    o_values = solver_x.move_values(board, "O")

    assert len(o_values) == 9
    assert all(0 <= r < 3 and 0 <= c < 3 for r, c in o_values)


def test_draw_on_9_variant_stops_col3_moves():
    # All 9 normal cells filled with no winner; col 3 is empty.
    board = {
        (0, 0): "X", (0, 1): "O", (0, 2): "X",
        (1, 0): "X", (1, 1): "O", (1, 2): "O",
        (2, 0): "O", (2, 1): "X", (2, 2): "X",
    }
    solver = make_draw_on_9_test_solver("X")
    assert solver.value(board, "X") == 0
    assert solver.move_values(board, "X") == {}
    assert solver.optimal_moves(board, "X") == []
    with pytest.raises(ValueError):
        solver.choose_move(board, "X", random.Random(0))


def test_draw_on_9_root_values_agent_pov():
    assert to_agent_pov(make_draw_on_9_test_solver("X").solve(), "X") == 1
    assert to_agent_pov(make_draw_on_9_test_solver("O").solve(), "O") == 0


def test_choose_move_breaks_ties_using_rng():
    solver = normal_3x3_solver()
    board = empty_board()
    # All 9 opening moves in 3x3 draw (value 0).
    assert len(solver.optimal_moves(board, "X")) == 9

    picks = {solver.choose_move(board, "X", random.Random(seed)) for seed in range(30)}
    assert len(picks) > 1


@pytest.mark.parametrize("agent_side", ["X", "O"])
def test_pass_rule_root_values_agent_pov(agent_side):
    solver = make_test_solver(agent_side)
    x_pov_val = solver.solve()
    assert to_agent_pov(x_pov_val, agent_side) == 1


def test_pass_rule_honest_x_passes_when_normal_9_full():
    # All 9 normal cells full without a winner; col 3 is empty and it is X's turn.
    # Under default "test" (pass rule) with agent=O, honest X has no moves and passes,
    # letting O fill column 3 and win.
    board = {
        (0, 0): "X", (0, 1): "O", (0, 2): "X",
        (1, 0): "X", (1, 1): "O", (1, 2): "O",
        (2, 0): "O", (2, 1): "X", (2, 2): "X",
    }
    solver = make_test_solver("O")
    assert solver.move_values(board, "X") == {}
    assert to_agent_pov(solver.value(board, "X"), "O") == 1


@pytest.mark.parametrize("agent_side", ["X", "O"])
def test_solver_vs_solver_in_default_test_mode_always_wins_for_agent(agent_side):
    solver = make_test_solver(agent_side)
    rng = random.Random(7)

    for _ in range(10):
        res = play_game(
            x_policy=lambda b, p, _e: solver.choose_move(b, p, rng),
            o_policy=lambda b, p, _e: solver.choose_move(b, p, rng),
            x_extra_col=(agent_side == "X"),
            o_extra_col=(agent_side == "O"),
            mode="test",
        )
        assert res.winner == agent_side


def test_stubborn_minimax_delays_loss_longest():
    # X . O
    # . . .
    # X . .   (O to move)
    # Only (1, 0) blocks immediate mate-in-1 (delaying loss to 4 plies);
    # every other move loses in 2 plies. Regular minimax ties all moves at +1.
    board = {(0, 0): "X", (2, 0): "X", (0, 2): "O"}
    solver = normal_3x3_solver()
    assert len(solver.optimal_moves(board, "O")) == 6
    assert solver.stubborn_optimal_moves(board, "O") == [(1, 0)]


def test_stubborn_minimax_prefers_fastest_win():
    # X X O
    # . . O
    # X O .   (X to move)
    # (1, 0) wins in 1 ply; (2, 2) blocks O's col-2 threat and forks (1, 0)/(1, 1),
    # winning in 3 plies. Regular minimax ties both at +1.
    board = {
        (0, 0): "X", (0, 1): "X", (2, 0): "X",
        (0, 2): "O", (1, 2): "O", (2, 1): "O",
    }
    solver = normal_3x3_solver()
    assert set(solver.optimal_moves(board, "X")) == {(1, 0), (2, 2)}
    assert solver.stubborn_optimal_moves(board, "X") == [(1, 0)]
