"""Tabular Q-learning agent with mover-POV state lookup and persistence."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

from game import Board, Move, MoverView, Player, legal_moves, to_mover_view


class QAgent:
    """Tabular Q-agent storing values keyed by ``(mover_pov_state, move)``."""

    def __init__(self) -> None:
        self.q_table: dict[tuple[MoverView, Move], float] = {}

    def get_q(self, state_view: MoverView, move: Move) -> float:
        """Return Q(state_view, move), defaulting unseen pairs to 0.0."""
        return self.q_table.get((state_view, move), 0.0)

    def set_q(self, state_view: MoverView, move: Move, value: float) -> None:
        """Store ``value`` for ``(state_view, move)`` in the Q-table."""
        self.q_table[(state_view, move)] = value

    def max_q(self, board: Board, player: Player, allow_extra_col: bool) -> float:
        """Return the maximum Q-value across legal moves at ``(board, player)``."""
        moves = legal_moves(board, allow_extra_col)
        if not moves:
            return 0.0
        state_view = to_mover_view(board, player)
        return max(self.get_q(state_view, move) for move in moves)

    def q_value_gap(self, board: Board, player: Player, allow_extra_col: bool) -> float:
        """Return ``max(Q) - min(Q)`` across legal moves at ``(board, player)``."""
        moves = legal_moves(board, allow_extra_col)
        if len(moves) < 2:
            return 0.0
        state_view = to_mover_view(board, player)
        values = [self.get_q(state_view, move) for move in moves]
        return max(values) - min(values)

    def choose_move(
        self,
        board: Board,
        player: Player,
        allow_extra_col: bool,
        epsilon: float,
        rng: random.Random,
    ) -> Move:
        """Pick an ε-greedy legal move, breaking greedy ties uniformly at random."""
        moves = legal_moves(board, allow_extra_col)
        if not moves:
            raise ValueError("Cannot choose a move from a board with no legal moves")

        if epsilon > 0.0 and rng.random() < epsilon:
            return rng.choice(moves)

        state_view = to_mover_view(board, player)
        q_vals = [self.get_q(state_view, move) for move in moves]
        best_q = max(q_vals)
        best_moves = [move for move, q in zip(moves, q_vals) if q == best_q]
        return rng.choice(best_moves)

    def save(self, path: str | Path) -> None:
        """Persist the Q-table to ``path`` with pickle."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            pickle.dump(self.q_table, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> QAgent:
        """Load a saved Q-table from ``path`` into a new ``QAgent``."""
        agent = cls()
        with Path(path).open("rb") as f:
            agent.q_table = pickle.load(f)
        return agent
