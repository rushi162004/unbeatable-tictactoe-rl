"""Self-play Q-learning training loop, ε-schedule, and progress logging."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from agent import QAgent
from game import (
    Move,
    MoverView,
    Player,
    apply_move,
    check_winner,
    empty_board,
    is_draw,
    other_player,
    to_mover_view,
)


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and logging configuration for self-play training."""

    mode: Literal["3x4", "3x3"] = "3x4"
    num_games: int = 500_000
    alpha: float = 0.2
    eps_start: float = 1.0
    eps_end: float = 0.05
    gamma: float = 1.0
    reward_win: float = 1.0
    reward_draw: float = -50.0
    reward_loss: float = -100.0
    log_every: int = 10_000
    seed: int = 0


@dataclass(frozen=True)
class TrainLogEntry:
    """Windowed training metrics emitted every ``log_every`` games."""

    game: int
    epsilon: float
    x_win_rate: float
    o_win_rate: float
    draw_rate: float
    avg_o_q_gap: float
    q_table_size: int


def epsilon_for_game(game_idx: int, config: TrainConfig) -> float:
    """Linearly decay epsilon from ``eps_start`` to ``eps_end`` over ``num_games``."""
    if config.num_games <= 1:
        return config.eps_end
    progress = min(max(game_idx / (config.num_games - 1), 0.0), 1.0)
    return config.eps_start + progress * (config.eps_end - config.eps_start)


def _td_update(
    agent: QAgent,
    state_view: MoverView,
    move: Move,
    target: float,
    alpha: float,
) -> None:
    """Apply one tabular TD(0) update: Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))."""
    old_q = agent.get_q(state_view, move)
    agent.set_q(state_view, move, old_q + alpha * (target - old_q))


def play_training_game(
    agent: QAgent,
    config: TrainConfig,
    epsilon: float,
    rng: random.Random,
) -> tuple[Player | None, list[float]]:
    """Play one self-play game and return ``(winner, o_q_gaps)``.

    ``o_q_gaps`` records ``max(Q) - min(Q)`` at every O turn so we can track
    whether O's Q-values differentiate during training.
    """
    allow_extra_col = config.mode == "3x4"
    board = empty_board()
    turn: Player = "X"
    o_q_gaps: list[float] = []

    # Each player's most recent (mover-POV state, move) before the opponent replied.
    last_step: dict[Player, tuple[MoverView, Move] | None] = {"X": None, "O": None}

    while True:
        # When `turn` is about to move again, `board` is the s' reached after
        # the opponent's reply, so update `turn`'s previous (state, action).
        prev = last_step[turn]
        if prev is not None:
            prev_state, prev_move = prev
            target = config.gamma * agent.max_q(board, turn, allow_extra_col)
            _td_update(agent, prev_state, prev_move, target, config.alpha)

        if turn == "O":
            o_q_gaps.append(agent.q_value_gap(board, "O", allow_extra_col))

        state_view = to_mover_view(board, turn)
        move = agent.choose_move(board, turn, allow_extra_col, epsilon, rng)
        last_step[turn] = (state_view, move)

        next_board = apply_move(board, move, turn)
        winner = check_winner(next_board, move)
        if winner is not None:
            loser = other_player(winner)
            win_step = last_step[winner]
            if win_step is not None:
                _td_update(agent, win_step[0], win_step[1], config.reward_win, config.alpha)
            lose_step = last_step[loser]
            if lose_step is not None:
                _td_update(agent, lose_step[0], lose_step[1], config.reward_loss, config.alpha)
            return winner, o_q_gaps

        if is_draw(next_board, config.mode):
            for player in ("X", "O"):
                step = last_step[player]
                if step is not None:
                    _td_update(agent, step[0], step[1], config.reward_draw, config.alpha)
            return None, o_q_gaps

        board = next_board
        turn = other_player(turn)


def train_self_play(config: TrainConfig) -> tuple[QAgent, list[TrainLogEntry]]:
    """Run ``config.num_games`` self-play games and return ``(agent, logs)``."""
    rng = random.Random(config.seed)
    agent = QAgent()
    logs: list[TrainLogEntry] = []

    x_wins = 0
    o_wins = 0
    draws = 0
    window_games = 0
    o_gap_sum = 0.0
    o_gap_count = 0

    for game_idx in range(config.num_games):
        epsilon = epsilon_for_game(game_idx, config)
        winner, o_q_gaps = play_training_game(agent, config, epsilon, rng)

        window_games += 1
        if winner == "X":
            x_wins += 1
        elif winner == "O":
            o_wins += 1
        else:
            draws += 1

        o_gap_sum += sum(o_q_gaps)
        o_gap_count += len(o_q_gaps)

        game_num = game_idx + 1
        if config.log_every > 0 and (
            game_num % config.log_every == 0 or game_num == config.num_games
        ):
            logs.append(
                TrainLogEntry(
                    game=game_num,
                    epsilon=epsilon,
                    x_win_rate=x_wins / window_games,
                    o_win_rate=o_wins / window_games,
                    draw_rate=draws / window_games,
                    avg_o_q_gap=(o_gap_sum / o_gap_count) if o_gap_count else 0.0,
                    q_table_size=len(agent.q_table),
                )
            )
            x_wins = 0
            o_wins = 0
            draws = 0
            window_games = 0
            o_gap_sum = 0.0
            o_gap_count = 0

    return agent, logs
