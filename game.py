"""Game rules, loophole legal-move check, and mover-POV state encoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

ROWS = 3
NORMAL_COLS = 3
LOOPHOLE_COLS = 4

Player = Literal["X", "O"]
Move = tuple[int, int]
Board = dict[Move, Player]
GameMode = Literal["3x3", "3x4", "test", "test_draw_on_9"]
MoverView = tuple[tuple[Move, Literal["mine", "theirs"]], ...]
Policy = Callable[[Board, Player, bool], Move]

# Four line axes through a cell: horizontal, vertical, main diagonal, anti-diagonal.
_AXES: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))


def other_player(player: Player) -> Player:
    """Return the opposing mark ('O' for 'X', 'X' for 'O')."""
    if player == "X":
        return "O"
    if player == "O":
        return "X"
    raise ValueError(f"Invalid player: {player!r}")


def empty_board() -> Board:
    """Return a fresh empty board dict."""
    return {}


def is_legal(board: Board, move: Move, allow_extra_col: bool) -> bool:
    """Return True if ``move`` is in bounds and unoccupied.

    ``allow_extra_col`` simulates the missing column upper-bound check in the
    rules: when True, column index 3 is accepted as legal (creating a 3x4 = 12
    cell reachable area) instead of stopping at column index 2.
    """
    row, col = move
    max_cols = LOOPHOLE_COLS if allow_extra_col else NORMAL_COLS
    return 0 <= row < ROWS and 0 <= col < max_cols and move not in board


def legal_moves(board: Board, allow_extra_col: bool) -> list[Move]:
    """Return all legal ``(row, col)`` moves on ``board``.

    ``allow_extra_col`` simulates the missing column upper-bound check, opening
    column 3 (12 total cells) when True vs. only the 9 normal cells when False.
    """
    max_cols = LOOPHOLE_COLS if allow_extra_col else NORMAL_COLS
    return [
        (r, c)
        for r in range(ROWS)
        for c in range(max_cols)
        if (r, c) not in board
    ]


def apply_move(board: Board, move: Move, player: Player) -> Board:
    """Return a new board dict with ``player`` placed at ``move``."""
    if move in board:
        raise ValueError(f"Cell {move} is already occupied by {board[move]!r}")
    if player not in ("X", "O"):
        raise ValueError(f"Invalid player: {player!r}")
    return {**board, move: player}


def check_winner(board: Board, last_move: Move) -> Player | None:
    """Return the winning player if ``last_move`` completes 3 in a row, else None.

    Checks all four axes radiating from ``last_move`` rather than a hard-coded
    list of 3x3 lines, so any 3-in-a-row including column 3 is detected.
    """
    player = board.get(last_move)
    if player is None:
        return None

    r, c = last_move
    for dr, dc in _AXES:
        count = 1
        for sign in (1, -1):
            step = 1
            while board.get((r + sign * step * dr, c + sign * step * dc)) == player:
                count += 1
                step += 1
        if count >= 3:
            return player
    return None


def is_draw(board: Board, mode: GameMode) -> bool:
    """Return True if the draw fullness rule for ``mode`` is met.

    Call this after ``check_winner`` returns None:
    - ``'3x3'``: all 9 normal cells are occupied.
    - ``'3x4'`` / ``'test'``: all 12 cells (including column 3) are occupied.
    - ``'test_draw_on_9'``: all 9 normal cells are occupied, even if column 3 is open.
    """
    if mode in ("3x3", "test_draw_on_9"):
        cols = NORMAL_COLS
    elif mode in ("3x4", "test"):
        cols = LOOPHOLE_COLS
    else:
        raise ValueError(f"Unknown game mode: {mode!r}")

    return all((r, c) in board for r in range(ROWS) for c in range(cols))


@dataclass(frozen=True)
class GameResult:
    """Outcome and trajectory recorded by ``play_game``."""

    winner: Player | None
    moves: list[tuple[Player, Move]]
    passes: list[Player]


def play_game(
    x_policy: Policy,
    o_policy: Policy,
    x_extra_col: bool,
    o_extra_col: bool,
    mode: GameMode,
) -> GameResult:
    """Run one complete game, implementing the pass rule in ``'test'`` mode.

    When ``mode == 'test'``, a player with no legal moves passes if the
    opponent still has legal moves (i.e. 9 normal cells are full while column 3
    still has empty cells), and the game ends only on a win or a 12-cell draw.
    """
    board = empty_board()
    turn: Player = "X"
    moves: list[tuple[Player, Move]] = []
    passes: list[Player] = []

    while True:
        if is_draw(board, mode):
            return GameResult(winner=None, moves=moves, passes=passes)

        allow_extra = x_extra_col if turn == "X" else o_extra_col
        legal = legal_moves(board, allow_extra)
        if not legal:
            opp_extra = o_extra_col if turn == "X" else x_extra_col
            if mode == "test" and legal_moves(board, opp_extra):
                passes.append(turn)
                turn = other_player(turn)
                continue
            return GameResult(winner=None, moves=moves, passes=passes)

        policy = x_policy if turn == "X" else o_policy
        move = policy(board, turn, allow_extra)
        if not is_legal(board, move, allow_extra):
            raise ValueError(f"Illegal move {move} chosen by {turn}")

        board = apply_move(board, move, turn)
        moves.append((turn, move))

        if check_winner(board, move) == turn:
            return GameResult(winner=turn, moves=moves, passes=passes)
        if is_draw(board, mode):
            return GameResult(winner=None, moves=moves, passes=passes)

        turn = other_player(turn)


def to_mover_view(board: Board, mover: Player) -> MoverView:
    """Encode ``board`` from ``mover``'s point of view as a hashable tuple.

    Marks equal to ``mover`` become ``'mine'`` and the opponent's marks become
    ``'theirs'``, allowing one Q-table to serve both X and O.
    """
    if mover not in ("X", "O"):
        raise ValueError(f"Invalid mover: {mover!r}")
    return tuple(
        sorted(
            (pos, "mine" if mark == mover else "theirs")
            for pos, mark in board.items()
        )
    )
