"""Unit tests for QAgent and train.py scaffolding."""

import random

from agent import QAgent
from game import empty_board, to_mover_view
from train import TrainConfig, epsilon_for_game, play_training_game, train_self_play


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
    agent1, logs1 = train_self_play(cfg)
    agent2, logs2 = train_self_play(cfg)

    assert len(logs1) == 2
    assert logs1[0].game == 25
    assert logs1[1].game == 50
    assert logs1 == logs2
    assert agent1.q_table == agent2.q_table


def test_td_update_win_and_bootstrap_across_two_games(monkeypatch):
    # Force a deterministic 5-move X win:
    # X: (0,0) -> O: (1,0) -> X: (0,1) -> O: (1,1) -> X: (0,2) wins.
    script = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]
    agent = QAgent()
    cfg = TrainConfig(mode="3x3", alpha=0.5, gamma=1.0, reward_win=1.0, reward_loss=-100.0)

    def run_scripted_game():
        moves = iter(script)
        monkeypatch.setattr(agent, "choose_move", lambda *args, **kwargs: next(moves))
        return play_training_game(agent, cfg, epsilon=0.0, rng=random.Random(0))

    winner1, gaps1 = run_scripted_game()
    assert winner1 == "X"
    assert len(gaps1) == 2  # O moved twice

    b4 = {(0, 0): "X", (1, 0): "O", (0, 1): "X", (1, 1): "O"}
    b3 = {(0, 0): "X", (1, 0): "O", (0, 1): "X"}
    b2 = {(0, 0): "X", (1, 0): "O"}

    # Game 1 terminal updates: X's final move gets alpha * +1, O's last move gets alpha * -100.
    assert agent.get_q(to_mover_view(b4, "X"), (0, 2)) == 0.5
    assert agent.get_q(to_mover_view(b3, "O"), (1, 1)) == -50.0
    # Earlier move (0,1) at b2 updated toward max_q(b4, "X") which was 0.0 during game 1.
    assert agent.get_q(to_mover_view(b2, "X"), (0, 1)) == 0.0

    # Game 2 along the same moves: X's move (0,1) at b2 now bootstraps from Q(b4, (0,2)) = 0.5!
    winner2, _ = run_scripted_game()
    assert winner2 == "X"
    assert agent.get_q(to_mover_view(b2, "X"), (0, 1)) == 0.25
    assert agent.get_q(to_mover_view(b4, "X"), (0, 2)) == 0.75
    assert agent.get_q(to_mover_view(b3, "O"), (1, 1)) == -75.0


def test_td_update_draw_updates_both_players_last_moves(monkeypatch):
    # 9-move 3x3 draw:
    # X O X
    # X O O
    # O X X
    script = [
        (0, 0), (0, 1),
        (0, 2), (1, 1),
        (1, 0), (1, 2),
        (2, 1), (2, 0),
        (2, 2),
    ]
    agent = QAgent()
    cfg = TrainConfig(mode="3x3", alpha=0.5, gamma=1.0, reward_draw=-50.0)
    moves = iter(script)
    monkeypatch.setattr(agent, "choose_move", lambda *args, **kwargs: next(moves))

    winner, gaps = play_training_game(agent, cfg, epsilon=0.0, rng=random.Random(0))
    assert winner is None
    assert len(gaps) == 4

    b8 = {
        (0, 0): "X", (0, 1): "O", (0, 2): "X",
        (1, 0): "X", (1, 1): "O", (1, 2): "O",
        (2, 0): "O", (2, 1): "X",
    }
    b7 = {k: v for k, v in b8.items() if k != (2, 0)}

    # Both X's 9th move and O's 8th move receive alpha * reward_draw = -25.0.
    assert agent.get_q(to_mover_view(b8, "X"), (2, 2)) == -25.0
    assert agent.get_q(to_mover_view(b7, "O"), (2, 0)) == -25.0


def test_train_self_play_populates_q_table_and_o_gap():
    cfg = TrainConfig(mode="3x4", num_games=2000, log_every=1000, seed=7)
    agent, logs = train_self_play(cfg)

    assert len(logs) == 2
    assert logs[-1].q_table_size > 100
    assert logs[-1].avg_o_q_gap > 0.0
    assert max(agent.q_table.values()) > 0.0
    assert min(agent.q_table.values()) < -50.0
