"""Unit tests for game rules, loophole bounds, draw modes, and POV encoding."""

import pytest

from game import (
    apply_move,
    check_winner,
    empty_board,
    is_draw,
    is_legal,
    legal_moves,
    other_player,
    play_game,
    to_mover_view,
)

# All 8 winning lines in the standard 3x3 board.
NORMAL_LINES = [
    # Horizontal
    [(0, 0), (0, 1), (0, 2)],
    [(1, 0), (1, 1), (1, 2)],
    [(2, 0), (2, 1), (2, 2)],
    # Vertical
    [(0, 0), (1, 0), (2, 0)],
    [(0, 1), (1, 1), (2, 1)],
    [(0, 2), (1, 2), (2, 2)],
    # Diagonals
    [(0, 0), (1, 1), (2, 2)],
    [(2, 0), (1, 1), (0, 2)],
]

# 6 extra winning lines unlocked by column 3 (total = 14 lines in 3x4).
EXTRA_COL_LINES = [
    # Horizontal shifted right
    [(0, 1), (0, 2), (0, 3)],
    [(1, 1), (1, 2), (1, 3)],
    [(2, 1), (2, 2), (2, 3)],
    # Vertical in column 3
    [(0, 3), (1, 3), (2, 3)],
    # Diagonals shifted right
    [(0, 1), (1, 2), (2, 3)],
    [(2, 1), (1, 2), (0, 3)],
]


def test_other_player():
    assert other_player("X") == "O"
    assert other_player("O") == "X"


def test_apply_move_is_non_mutating():
    b0 = empty_board()
    b1 = apply_move(b0, (1, 1), "X")
    b2 = apply_move(b1, (0, 3), "O")

    assert b0 == {}
    assert b1 == {(1, 1): "X"}
    assert b2 == {(1, 1): "X", (0, 3): "O"}


def test_legal_moves_counts_and_bounds():
    board = empty_board()
    normal = legal_moves(board, allow_extra_col=False)
    loophole = legal_moves(board, allow_extra_col=True)

    assert len(normal) == 9
    assert len(loophole) == 12
    assert all(0 <= r < 3 and 0 <= c < 3 for r, c in normal)
    assert all(0 <= r < 3 and 0 <= c < 4 for r, c in loophole)
    assert (0, 3) not in normal
    assert (0, 3) in loophole


@pytest.mark.parametrize(
    "bad_move",
    [
        (0, 4),
        (1, 4),
        (2, 4),  # column 4 is out of bounds even with loophole
        (3, 0),
        (3, 2),
        (3, 3),  # row 3 is out of bounds even with loophole
        (-1, 0),
        (0, -1),
    ],
)
def test_out_of_bounds_illegal_even_with_loophole(bad_move):
    board = empty_board()
    assert not is_legal(board, bad_move, allow_extra_col=False)
    assert not is_legal(board, bad_move, allow_extra_col=True)


@pytest.mark.parametrize("allow_extra_col", [False, True])
def test_occupied_cells_illegal_in_every_mode(allow_extra_col):
    board = apply_move(empty_board(), (1, 1), "X")
    assert not is_legal(board, (1, 1), allow_extra_col=allow_extra_col)
    assert (1, 1) not in legal_moves(board, allow_extra_col=allow_extra_col)

    if allow_extra_col:
        board_col3 = apply_move(board, (2, 3), "O")
        assert not is_legal(board_col3, (2, 3), allow_extra_col=True)
        assert (2, 3) not in legal_moves(board_col3, allow_extra_col=True)


def test_occupied_cell_rejected_by_apply_move():
    board = apply_move(empty_board(), (0, 0), "X")
    with pytest.raises(ValueError):
        apply_move(board, (0, 0), "O")


def test_all_14_winning_lines_detected():
    all_lines = NORMAL_LINES + EXTRA_COL_LINES
    assert len(all_lines) == 14

    for line in all_lines:
        for last_idx in range(3):
            board = empty_board()
            for pos in line:
                board = apply_move(board, pos, "X")
            assert check_winner(board, line[last_idx]) == "X"


def test_no_false_win_and_no_negative_index_wraparound():
    # Two in a row at column 0 and column 2 should NOT wrap around via negative indices.
    board = {(0, 0): "X", (0, 2): "X"}
    assert check_winner(board, (0, 0)) is None
    assert check_winner(board, (0, 2)) is None

    # Broken 3-cell span across columns 0, 1, 3 is not contiguous.
    board_gap = {(1, 0): "O", (1, 1): "O", (1, 3): "O"}
    assert check_winner(board_gap, (1, 3)) is None

    # Corner-wrapping diagonal check: (0, 0), (1, 2), (2, 1) is not a line.
    board_weird = {(0, 0): "X", (1, 2): "X", (2, 1): "X"}
    assert check_winner(board_weird, (0, 0)) is None


def test_draw_rules_by_mode():
    # Full 9 normal cells with no 3-in-a-row:
    # X O X
    # X O O
    # O X X
    nine_full = {
        (0, 0): "X", (0, 1): "O", (0, 2): "X",
        (1, 0): "X", (1, 1): "O", (1, 2): "O",
        (2, 0): "O", (2, 1): "X", (2, 2): "X",
    }
    assert check_winner(nine_full, (2, 2)) is None
    assert is_draw(nine_full, "3x3") is True
    assert is_draw(nine_full, "test_draw_on_9") is True
    # Under default "test" (pass rule) and "3x4", col 3 is open so not a draw yet.
    assert is_draw(nine_full, "test") is False
    assert is_draw(nine_full, "3x4") is False

    # Separate 12-cell drawn board (6 X, 6 O) with no 3-in-a-row anywhere:
    # X X O O
    # O O X X
    # X O X O
    twelve_full = {
        (0, 0): "X", (0, 1): "X", (0, 2): "O", (0, 3): "O",
        (1, 0): "O", (1, 1): "O", (1, 2): "X", (1, 3): "X",
        (2, 0): "X", (2, 1): "O", (2, 2): "X", (2, 3): "O",
    }
    for pos in twelve_full:
        assert check_winner(twelve_full, pos) is None
    assert is_draw(twelve_full, "3x4") is True
    assert is_draw(twelve_full, "test") is True


def test_win_on_last_normal_cell_takes_precedence_over_draw():
    # 9th normal cell completes X's diagonal (0,0)-(1,1)-(2,2).
    board = {
        (0, 0): "X", (0, 1): "O", (0, 2): "X",
        (1, 0): "O", (1, 1): "X", (1, 2): "O",
        (2, 0): "O", (2, 1): "X", (2, 2): "X",
    }
    assert check_winner(board, (2, 2)) == "X"


def test_to_mover_view_symmetry_and_hashability():
    board_x_pov = {(0, 0): "X", (1, 3): "O"}
    board_o_pov = {(0, 0): "O", (1, 3): "X"}

    view_x = to_mover_view(board_x_pov, "X")
    view_o = to_mover_view(board_o_pov, "O")

    assert view_x == (((0, 0), "mine"), ((1, 3), "theirs"))
    assert view_x == view_o
    assert hash(view_x) == hash(view_o)
    assert to_mover_view(board_x_pov, "O") == (((0, 0), "theirs"), ((1, 3), "mine"))


def test_play_game_implements_passing_in_test_mode():
    # Sequence of moves that fills all 9 normal cells with no winner:
    # X O X
    # X O O
    # O X X
    x_script = iter([(0, 0), (0, 2), (1, 0), (2, 1), (2, 2)])
    o_script = iter([(0, 1), (1, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])

    res_pass = play_game(
        x_policy=lambda b, p, e: next(x_script),
        o_policy=lambda b, p, e: next(o_script),
        x_extra_col=False,
        o_extra_col=True,
        mode="test",
    )
    assert res_pass.winner == "O"
    # After X fills the 9th cell, O plays (0, 3), X passes once, and O wins on row 1 at (1, 3).
    assert res_pass.passes == ["X"]
    assert res_pass.moves[-2:] == [("O", (0, 3)), ("O", (1, 3))]

    # Under the old draw-on-9 rule, the same opening ends in a draw at move 9.
    x_script_9 = iter([(0, 0), (0, 2), (1, 0), (2, 1), (2, 2)])
    o_script_9 = iter([(0, 1), (1, 1), (1, 2), (2, 0)])
    res_draw9 = play_game(
        x_policy=lambda b, p, e: next(x_script_9),
        o_policy=lambda b, p, e: next(o_script_9),
        x_extra_col=False,
        o_extra_col=True,
        mode="test_draw_on_9",
    )
    assert res_draw9.winner is None
    assert res_draw9.passes == []
    assert len(res_draw9.moves) == 9
