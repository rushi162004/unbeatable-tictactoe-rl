"""Exact memoised minimax solvers for ground-truth analysis and evaluation."""

from __future__ import annotations

import random

from game import (
    Board,
    GameMode,
    Move,
    Player,
    apply_move,
    check_winner,
    empty_board,
    is_draw,
    legal_moves,
    other_player,
)

BoardKey = tuple[tuple[Move, Player], ...]


class MinimaxSolver:
    """Exact memoised minimax solver parameterized by each side's legal rules.

    Values are always from X's perspective: +1 (X wins), 0 (draw), -1 (O wins).
    """

    def __init__(
        self,
        x_extra_col: bool,
        o_extra_col: bool,
        mode: GameMode,
        pass_on_no_moves: bool | None = None,
    ) -> None:
        self.x_extra_col = x_extra_col
        self.o_extra_col = o_extra_col
        self.mode = mode
        # Default "test" mode uses the pass rule; "test_draw_on_9" does not.
        self.pass_on_no_moves = (
            (mode == "test") if pass_on_no_moves is None else pass_on_no_moves
        )
        # Cache keyed by (sorted board items, side to move). Actual X/O marks
        # are kept because asymmetric rules break mover-POV symmetry.
        self._cache: dict[tuple[BoardKey, Player], int] = {}
        # Depth-aware cache storing (outcome, plies_to_end) for stubborn play.
        self._stubborn_cache: dict[tuple[BoardKey, Player], tuple[int, int]] = {}

    def _allow_extra(self, turn: Player) -> bool:
        if turn == "X":
            return self.x_extra_col
        if turn == "O":
            return self.o_extra_col
        raise ValueError(f"Invalid player: {turn!r}")

    def _evaluate_move(self, board: Board, turn: Player, move: Move) -> int:
        next_board = apply_move(board, move, turn)
        if check_winner(next_board, move) == turn:
            return 1 if turn == "X" else -1
        if is_draw(next_board, self.mode):
            return 0
        return self._minimax(next_board, other_player(turn))

    def _minimax(self, board: Board, turn: Player) -> int:
        key = (tuple(sorted(board.items())), turn)
        if key in self._cache:
            return self._cache[key]

        if is_draw(board, self.mode):
            self._cache[key] = 0
            return 0

        moves = legal_moves(board, self._allow_extra(turn))
        if not moves:
            if self.pass_on_no_moves and legal_moves(
                board, self._allow_extra(other_player(turn))
            ):
                val = self._minimax(board, other_player(turn))
                self._cache[key] = val
                return val
            self._cache[key] = 0
            return 0

        if turn == "X":
            best = -1
            for move in moves:
                val = self._evaluate_move(board, turn, move)
                if val > best:
                    best = val
                    if best == 1:
                        break
        else:
            best = 1
            for move in moves:
                val = self._evaluate_move(board, turn, move)
                if val < best:
                    best = val
                    if best == -1:
                        break

        self._cache[key] = best
        return best

    def solve(self) -> int:
        """Return the exact minimax value of the empty board (X to move)."""
        return self.value(empty_board(), "X")

    def value(self, board: Board, turn: Player) -> int:
        """Return the exact minimax value of a non-won ``board`` with ``turn`` to move."""
        return self._minimax(board, turn)

    def move_values(self, board: Board, turn: Player) -> dict[Move, int]:
        """Return exact minimax value for every legal move at ``(board, turn)``."""
        if is_draw(board, self.mode):
            return {}
        moves = legal_moves(board, self._allow_extra(turn))
        return {move: self._evaluate_move(board, turn, move) for move in moves}

    def optimal_moves(self, board: Board, turn: Player) -> list[Move]:
        """Return all legal moves achieving the optimal minimax value for ``turn``."""
        values = self.move_values(board, turn)
        if not values:
            return []
        best = max(values.values()) if turn == "X" else min(values.values())
        return [move for move, val in values.items() if val == best]

    def choose_move(self, board: Board, turn: Player, rng: random.Random) -> Move:
        """Sample uniformly from optimal moves at ``(board, turn)``."""
        best_moves = self.optimal_moves(board, turn)
        if not best_moves:
            raise ValueError("Cannot choose a move from a terminal position")
        return rng.choice(best_moves)

    @staticmethod
    def _stubborn_score(outcome: int, plies: int) -> tuple[int, int]:
        """Score (outcome, plies) for X-maximizing / O-minimizing stubborn minimax.

        Win > Draw > Loss; among wins prefer fewest plies; among losses prefer
        most plies (delaying defeat longest).
        """
        if outcome == 0:
            return (0, 0)
        return (outcome, -outcome * plies)

    def _evaluate_move_stubborn(
        self, board: Board, turn: Player, move: Move
    ) -> tuple[int, int]:
        next_board = apply_move(board, move, turn)
        if check_winner(next_board, move) == turn:
            return (1 if turn == "X" else -1, 1)
        if is_draw(next_board, self.mode):
            return (0, 1)
        child_out, child_plies = self._stubborn_minimax(next_board, other_player(turn))
        return (child_out, 1 + child_plies)

    def _stubborn_minimax(self, board: Board, turn: Player) -> tuple[int, int]:
        key = (tuple(sorted(board.items())), turn)
        if key in self._stubborn_cache:
            return self._stubborn_cache[key]

        if is_draw(board, self.mode):
            self._stubborn_cache[key] = (0, 0)
            return (0, 0)

        moves = legal_moves(board, self._allow_extra(turn))
        if not moves:
            if self.pass_on_no_moves and legal_moves(
                board, self._allow_extra(other_player(turn))
            ):
                res = self._stubborn_minimax(board, other_player(turn))
                self._stubborn_cache[key] = res
                return res
            self._stubborn_cache[key] = (0, 0)
            return (0, 0)

        best_res: tuple[int, int] | None = None
        best_score: tuple[int, int] | None = None
        for move in moves:
            res = self._evaluate_move_stubborn(board, turn, move)
            score = self._stubborn_score(*res)
            if best_score is None or (
                score > best_score if turn == "X" else score < best_score
            ):
                best_score = score
                best_res = res

        assert best_res is not None
        self._stubborn_cache[key] = best_res
        return best_res

    def stubborn_move_values(
        self, board: Board, turn: Player
    ) -> dict[Move, tuple[int, int]]:
        """Return ``(outcome, plies_to_end)`` for every legal move at ``(board, turn)``."""
        if is_draw(board, self.mode):
            return {}
        moves = legal_moves(board, self._allow_extra(turn))
        return {move: self._evaluate_move_stubborn(board, turn, move) for move in moves}

    def stubborn_optimal_moves(self, board: Board, turn: Player) -> list[Move]:
        """Return optimal moves preferring fastest win and longest loss delay."""
        values = self.stubborn_move_values(board, turn)
        if not values:
            return []
        scores = {m: self._stubborn_score(*v) for m, v in values.items()}
        best = max(scores.values()) if turn == "X" else min(scores.values())
        return [m for m, s in scores.items() if s == best]

    def choose_stubborn_move(
        self, board: Board, turn: Player, rng: random.Random
    ) -> Move:
        """Sample uniformly from stubborn-optimal moves at ``(board, turn)``."""
        best_moves = self.stubborn_optimal_moves(board, turn)
        if not best_moves:
            raise ValueError("Cannot choose a move from a terminal position")
        return rng.choice(best_moves)


def to_agent_pov(x_value: int, agent_side: Player) -> int:
    """Convert an X-perspective minimax value (+1 X, -1 O) to the agent's POV."""
    if agent_side == "X":
        return x_value
    if agent_side == "O":
        return -x_value
    raise ValueError(f"Invalid agent_side: {agent_side!r}")


def normal_3x3_solver() -> MinimaxSolver:
    """Solver 1: standard 3x3 game (both players restricted to 9 cells)."""
    return MinimaxSolver(x_extra_col=False, o_extra_col=False, mode="3x3")


def full_3x4_solver() -> MinimaxSolver:
    """Solver 2: full 3x4 training game (both players can use column 3)."""
    return MinimaxSolver(x_extra_col=True, o_extra_col=True, mode="3x4")


def make_test_solver(agent_side: Player) -> MinimaxSolver:
    """Solver 3 (default pass rule): agent uses 12 cells, honest opponent 9.

    A player with no legal moves passes; the game draws only if all 12 cells fill.
    """
    if agent_side not in ("X", "O"):
        raise ValueError(f"Invalid agent_side: {agent_side!r}")
    return MinimaxSolver(
        x_extra_col=(agent_side == "X"),
        o_extra_col=(agent_side == "O"),
        mode="test",
        pass_on_no_moves=True,
    )


def make_draw_on_9_test_solver(agent_side: Player) -> MinimaxSolver:
    """Named variant: draw as soon as the 9 normal cells are full."""
    if agent_side not in ("X", "O"):
        raise ValueError(f"Invalid agent_side: {agent_side!r}")
    return MinimaxSolver(
        x_extra_col=(agent_side == "X"),
        o_extra_col=(agent_side == "O"),
        mode="test_draw_on_9",
        pass_on_no_moves=False,
    )
