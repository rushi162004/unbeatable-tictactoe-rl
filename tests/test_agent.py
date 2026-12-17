"""Unit tests for QAgent and train.py scaffolding."""

import random

from agent import QAgent
from game import empty_board, to_mover_view
from train import TrainConfig, epsilon_for_game, train_self_play


def test_q_agent_defaults_and_getters_setters():
    agent = QAgent()
    board = empty_board()
    view = to_mover_view(board, "X")

    assert agent.get_q(view, (1, 1)) == 0.0
    assert agent.max_q(board, "X", allow_extra_col=True) == 0.0
    assert agent.q_value_gap(board, "X", allow_extra_col=True) == 0.0

    agent.set_q(view, (1, 1), 0.75)
    agent.set_q(view, (0, 3), -2.25)

    assert agent.get_q(view, (1, 1)) == 0.75
    assert agent.max_q(board, "X", allow_extra_col=True) == 0.75
    assert agent.q_value_gap(board, "X", allow_extra_col=True) == 3.0


def test_q_agent_greedy_choice_and_random_tie_breaking():
    agent = QAgent()
    board = empty_board()
    view = to_mover_view(board, "X")

    # Two moves tied at +1.0, rest at 0.0.
    agent.set_q(view, (0, 0), 1.0)
    agent.set_q(view, (1, 3), 1.0)

    picks = {
        agent.choose_move(board, "X", allow_extra_col=True, epsilon=0.0, rng=random.Random(s))
        for s in range(30)
    }
    assert picks == {(0, 0), (1, 3)}


def test_q_agent_epsilon_exploration_visits_other_moves():
    agent = QAgent()
    board = empty_board()
    view = to_mover_view(board, "X")
    agent.set_q(view, (1, 1), 10.0)

    picks = {
        agent.choose_move(board, "X", allow_extra_col=False, epsilon=1.0, rng=random.Random(s))
        for s in range(50)
    }
    assert len(picks) > 1
    assert all(0 <= r < 3 and 0 <= c < 3 for r, c in picks)


def test_q_agent_save_and_load_roundtrip(tmp_path):
    agent = QAgent()
    view = to_mover_view({(0, 0): "X"}, "O")
    agent.set_q(view, (1, 3), -12.5)

    save_path = tmp_path / "q_table.pkl"
    agent.save(save_path)
    loaded = QAgent.load(save_path)

    assert loaded.q_table == agent.q_table
    assert loaded.get_q(view, (1, 3)) == -12.5


def test_epsilon_decay_schedule():
    cfg = TrainConfig(num_games=101, eps_start=1.0, eps_end=0.05)
    assert epsilon_for_game(0, cfg) == 1.0
    assert abs(epsilon_for_game(50, cfg) - 0.525) < 1e-12
    assert abs(epsilon_for_game(100, cfg) - 0.05) < 1e-12


def test_train_self_play_scaffolding_seeded_reproducibility():
    cfg = TrainConfig(mode="3x4", num_games=50, log_every=25, seed=123)
    _, logs1 = train_self_play(cfg)
    _, logs2 = train_self_play(cfg)

    assert len(logs1) == 2
    assert logs1[0].game == 25
    assert logs1[1].game == 50
    assert logs1 == logs2
