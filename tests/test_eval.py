"""Unit tests for the evaluation harness."""

import random

from agent import QAgent
from evaluate import evaluate_agent, evaluate_side
from solver import make_test_solver, normal_3x3_solver


def test_optimal_policy_scores_100pct_wins_and_agreement_in_test_mode():
    rng = random.Random(0)
    for side in ("X", "O"):
        solver = make_test_solver(side)
        oracle = lambda board, turn, _allow, s=solver: s.choose_move(board, turn, rng)
        summary = evaluate_side(
            agent_or_policy=oracle,
            agent_side=side,
            opponent="minimax",
            num_games=50,
            mode="test",
            solver=solver,
            rng=rng,
        )
        assert summary.wins == 50
        assert summary.draws == 0
        assert summary.losses == 0
        assert summary.win_rate == 1.0
        assert summary.optimal_agreement_rate == 1.0
        assert summary.col3_usage_rate > 0.0
        assert summary.avg_first_col3_move is not None


def test_optimal_policy_draws_100pct_in_3x3_baseline():
    rng = random.Random(1)
    solver = normal_3x3_solver()
    oracle = lambda board, turn, _allow: solver.choose_move(board, turn, rng)

    for side in ("X", "O"):
        summary = evaluate_side(
            agent_or_policy=oracle,
            agent_side=side,
            opponent="minimax",
            num_games=40,
            mode="3x3",
            solver=solver,
            rng=rng,
        )
        assert summary.wins == 0
        assert summary.draws == 40
        assert summary.losses == 0
        assert summary.col3_usage_rate == 0.0
        assert summary.avg_first_col3_move is None
        assert summary.pass_game_rate == 0.0
        assert summary.optimal_agreement_rate == 1.0


def test_evaluate_agent_runs_all_matchups_and_tracks_passes():
    # Empty QAgent breaks ties randomly; verify structure, stubborn minimax, and split agreement.
    agent = QAgent()
    results = evaluate_agent(
        agent,
        mode="test",
        minimax_games=20,
        random_games=50,
        seed=42,
    )
    assert set(results.keys()) == {
        ("X", "minimax"),
        ("X", "stubborn_minimax"),
        ("X", "random"),
        ("O", "minimax"),
        ("O", "stubborn_minimax"),
        ("O", "random"),
    }
    for (side, opp), summary in results.items():
        assert summary.agent_side == side
        assert summary.opponent == opp
        assert summary.wins + summary.draws + summary.losses == summary.num_games
        assert 0.0 <= summary.optimal_agreement_rate <= 1.0
        assert summary.avg_game_length > 0.0
        assert (
            summary.won_positions
            + summary.drawn_positions
            + summary.lost_positions
            + summary.trivial_positions_excluded
        ) > 0
        # Lost positions never have differing legal-move values, so lost_positions == 0.
        assert summary.lost_positions == 0
        assert summary.lost_agreement_rate is None
