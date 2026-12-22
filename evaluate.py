"""Evaluation harness for frozen Q-agents against honest minimax and random play."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from agent import QAgent
from game import (
    LOOPHOLE_COLS,
    NORMAL_COLS,
    GameMode,
    Move,
    Player,
    Policy,
    apply_move,
    empty_board,
    legal_moves,
    play_game,
)
from solver import MinimaxSolver, make_test_solver, normal_3x3_solver, to_agent_pov

OpponentKind = Literal["minimax", "stubborn_minimax", "random"]


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated outcome, path, pass, and ground-truth agreement metrics."""

    agent_side: Player
    opponent: OpponentKind
    mode: Literal["test", "3x3"]
    num_games: int
    wins: int
    draws: int
    losses: int
    win_rate: float
    draw_rate: float
    loss_rate: float
    avg_game_length: float
    col3_usage_rate: float
    avg_first_col3_move: float | None
    pass_game_rate: float
    total_passes: int
    optimal_agreement_rate: float
    won_positions: int
    won_optimal: int
    won_agreement_rate: float | None
    drawn_positions: int
    drawn_optimal: int
    drawn_agreement_rate: float | None
    lost_positions: int
    lost_optimal: int
    lost_agreement_rate: float | None
    trivial_positions_excluded: int


def _as_policy(agent_or_policy: QAgent | Policy, rng: random.Random) -> Policy:
    if isinstance(agent_or_policy, QAgent):
        return lambda board, player, allow_extra: agent_or_policy.choose_move(
            board, player, allow_extra, epsilon=0.0, rng=rng
        )
    return agent_or_policy


def evaluate_side(
    agent_or_policy: QAgent | Policy,
    agent_side: Player,
    opponent: OpponentKind,
    num_games: int,
    mode: Literal["test", "3x3"],
    solver: MinimaxSolver,
    rng: random.Random,
) -> EvalSummary:
    """Evaluate ``agent_or_policy`` playing as ``agent_side`` against ``opponent``."""
    if agent_side not in ("X", "O"):
        raise ValueError(f"Invalid agent_side: {agent_side!r}")
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")

    # Warm the solver cache once so optimal_moves lookups are fast.
    solver.solve()

    agent_policy = _as_policy(agent_or_policy, rng)
    if opponent == "minimax":
        opp_policy: Policy = lambda board, player, _allow: solver.choose_move(
            board, player, rng
        )
    elif opponent == "stubborn_minimax":
        # Warm depth-aware cache for stubborn minimax as well.
        solver._stubborn_minimax(empty_board(), "X")
        opp_policy = lambda board, player, _allow: solver.choose_stubborn_move(
            board, player, rng
        )
    elif opponent == "random":
        opp_policy = lambda board, _player, allow_extra: rng.choice(
            legal_moves(board, allow_extra)
        )
    else:
        raise ValueError(f"Unknown opponent: {opponent!r}")

    allow_agent_extra = mode == "test"
    x_extra = allow_agent_extra and (agent_side == "X")
    o_extra = allow_agent_extra and (agent_side == "O")
    x_policy = agent_policy if agent_side == "X" else opp_policy
    o_policy = agent_policy if agent_side == "O" else opp_policy
    game_mode: GameMode = "test" if mode == "test" else "3x3"

    wins = 0
    draws = 0
    losses = 0
    total_length = 0
    col3_games = 0
    first_col3_sum = 0
    pass_games = 0
    total_passes = 0
    agent_positions = 0
    optimal_matches = 0
    won_positions = 0
    won_optimal = 0
    drawn_positions = 0
    drawn_optimal = 0
    lost_positions = 0
    lost_optimal = 0
    trivial_excluded = 0

    # Local per-board lookup cache for fast split agreement checks.
    pos_info_cache: dict[
        tuple[tuple[tuple[Move, Player], ...], Player],
        tuple[set[Move], int, bool],
    ] = {}

    col3_index = LOOPHOLE_COLS - 1
    assert col3_index == NORMAL_COLS

    for _ in range(num_games):
        result = play_game(x_policy, o_policy, x_extra, o_extra, game_mode)

        if result.winner == agent_side:
            wins += 1
        elif result.winner is None:
            draws += 1
        else:
            losses += 1

        total_length += len(result.moves)
        if result.passes:
            pass_games += 1
            total_passes += len(result.passes)

        # Replay trajectory to measure first column-3 move and solver agreement.
        board = empty_board()
        saw_col3 = False
        for ply_idx, (mover, move) in enumerate(result.moves, start=1):
            if mover == agent_side:
                agent_positions += 1
                bkey = (tuple(sorted(board.items())), agent_side)
                info = pos_info_cache.get(bkey)
                if info is None:
                    mv = solver.move_values(board, agent_side)
                    best_val = max(mv.values()) if agent_side == "X" else min(mv.values())
                    opt_set = {m for m, v in mv.items() if v == best_val}
                    pos_agent_val = to_agent_pov(best_val, agent_side)
                    non_trivial = len(set(mv.values())) > 1
                    info = (opt_set, pos_agent_val, non_trivial)
                    pos_info_cache[bkey] = info

                opt_set, pos_agent_val, non_trivial = info
                is_opt = move in opt_set
                if is_opt:
                    optimal_matches += 1

                if non_trivial:
                    if pos_agent_val == 1:
                        won_positions += 1
                        if is_opt:
                            won_optimal += 1
                    elif pos_agent_val == 0:
                        drawn_positions += 1
                        if is_opt:
                            drawn_optimal += 1
                    else:
                        lost_positions += 1
                        if is_opt:
                            lost_optimal += 1
                else:
                    trivial_excluded += 1

                if not saw_col3 and move[1] == col3_index:
                    saw_col3 = True
                    col3_games += 1
                    first_col3_sum += ply_idx
            board = apply_move(board, move, mover)

    return EvalSummary(
        agent_side=agent_side,
        opponent=opponent,
        mode=mode,
        num_games=num_games,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=wins / num_games,
        draw_rate=draws / num_games,
        loss_rate=losses / num_games,
        avg_game_length=total_length / num_games,
        col3_usage_rate=col3_games / num_games,
        avg_first_col3_move=(first_col3_sum / col3_games) if col3_games else None,
        pass_game_rate=pass_games / num_games,
        total_passes=total_passes,
        optimal_agreement_rate=(
            (optimal_matches / agent_positions) if agent_positions else 0.0
        ),
        won_positions=won_positions,
        won_optimal=won_optimal,
        won_agreement_rate=(won_optimal / won_positions) if won_positions else None,
        drawn_positions=drawn_positions,
        drawn_optimal=drawn_optimal,
        drawn_agreement_rate=(
            (drawn_optimal / drawn_positions) if drawn_positions else None
        ),
        lost_positions=lost_positions,
        lost_optimal=lost_optimal,
        lost_agreement_rate=(lost_optimal / lost_positions) if lost_positions else None,
        trivial_positions_excluded=trivial_excluded,
    )


def evaluate_agent(
    agent: QAgent,
    mode: Literal["test", "3x3"] = "test",
    minimax_games: int = 1000,
    random_games: int = 10_000,
    seed: int = 0,
    include_stubborn: bool = True,
) -> dict[tuple[Player, OpponentKind], EvalSummary]:
    """Evaluate a frozen ``QAgent`` as X and O against minimax, stubborn minimax, and random."""
    rng = random.Random(seed)
    results: dict[tuple[Player, OpponentKind], EvalSummary] = {}

    opponents: list[tuple[OpponentKind, int]] = [("minimax", minimax_games)]
    if include_stubborn:
        opponents.append(("stubborn_minimax", minimax_games))
    opponents.append(("random", random_games))

    for side in ("X", "O"):
        solver = make_test_solver(side) if mode == "test" else normal_3x3_solver()
        for opponent, n_games in opponents:
            results[(side, opponent)] = evaluate_side(
                agent_or_policy=agent,
                agent_side=side,
                opponent=opponent,
                num_games=n_games,
                mode=mode,
                solver=solver,
                rng=rng,
            )

    return results
