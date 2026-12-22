"""Benchmark, train (5 loophole seeds + 3x3 baseline), evaluate, and save results."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from agent import QAgent
from evaluate import EvalSummary, evaluate_agent
from solver import (
    full_3x4_solver,
    make_draw_on_9_test_solver,
    make_test_solver,
    normal_3x3_solver,
    to_agent_pov,
)
from train import TrainConfig, TrainLogEntry, train_self_play


def verify_ground_truth() -> dict[str, int]:
    """Run all exact solvers and return root values."""
    s1 = normal_3x3_solver().solve()
    s2 = full_3x4_solver().solve()
    s3_x = to_agent_pov(make_test_solver("X").solve(), "X")
    s3_o = to_agent_pov(make_test_solver("O").solve(), "O")
    s3_draw9_x = to_agent_pov(make_draw_on_9_test_solver("X").solve(), "X")
    s3_draw9_o = to_agent_pov(make_draw_on_9_test_solver("O").solve(), "O")
    return {
        "normal_3x3": s1,
        "full_3x4": s2,
        "test_pass_agent_X": s3_x,
        "test_pass_agent_O": s3_o,
        "test_draw_on_9_agent_X": s3_draw9_x,
        "test_draw_on_9_agent_O": s3_draw9_o,
    }


def benchmark_10k(alpha: float = 0.2, seed: int = 0) -> float:
    """Time 10,000 self-play games in 3x4 mode and return elapsed seconds."""
    cfg = TrainConfig(
        mode="3x4",
        num_games=10_000,
        alpha=alpha,
        log_every=10_000,
        seed=seed,
    )
    t0 = time.perf_counter()
    train_self_play(cfg)
    return time.perf_counter() - t0


def _serialize_eval(
    evals: dict[tuple[str, str], EvalSummary],
) -> dict[str, dict[str, object]]:
    return {f"{side}_vs_{opp}": asdict(summary) for (side, opp), summary in evals.items()}


def _format_eval_line(label: str, summary: EvalSummary) -> str:
    col3_move = (
        f"{summary.avg_first_col3_move:.2f}"
        if summary.avg_first_col3_move is not None
        else "-"
    )
    return (
        f"  {label:<18} | W/D/L: {summary.wins:5d}/{summary.draws:5d}/{summary.losses:5d} "
        f"({summary.win_rate * 100:5.1f}%/{summary.draw_rate * 100:5.1f}%/{summary.loss_rate * 100:5.1f}%) | "
        f"len={summary.avg_game_length:4.2f} | col3={summary.col3_usage_rate * 100:5.1f}% "
        f"(1st@{col3_move}) | pass={summary.pass_game_rate * 100:5.1f}% | "
        f"opt={summary.optimal_agreement_rate * 100:5.1f}%"
    )


def run_all(
    num_games: int,
    alpha: float,
    eps_start: float,
    eps_end: float,
    log_every: int,
    seeds: list[int],
    minimax_games: int,
    random_games: int,
    output_dir: Path,
) -> dict[str, object]:
    """Run solver checks, 10k benchmark, training, and evaluation, saving summary JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("1. Verifying ground-truth solvers...")
    solvers = verify_ground_truth()
    for k, v in solvers.items():
        print(f"   {k}: {v:+d}")

    print("\n2. Benchmarking 10,000 3x4 self-play games...")
    bench_s = benchmark_10k(alpha=alpha, seed=seeds[0])
    est_per_run = bench_s * (num_games / 10_000)
    print(
        f"   10,000 games took {bench_s:.3f}s "
        f"(~{est_per_run:.1f}s per {num_games:,}-game run)"
    )

    print(
        f"\n3. Training baseline (3x3, {num_games:,} games, alpha={alpha}, "
        f"eps={eps_start}->{eps_end}, seed={seeds[0]})..."
    )
    t0 = time.perf_counter()
    base_cfg = TrainConfig(
        mode="3x3",
        num_games=num_games,
        alpha=alpha,
        eps_start=eps_start,
        eps_end=eps_end,
        log_every=log_every,
        seed=seeds[0],
    )
    base_agent, base_logs = train_self_play(base_cfg)
    base_train_s = time.perf_counter() - t0
    base_agent.save(models_dir / f"baseline_seed_{seeds[0]}.pkl")
    base_eval = evaluate_agent(
        base_agent,
        mode="3x3",
        minimax_games=minimax_games,
        random_games=random_games,
        seed=100 + seeds[0],
    )
    print(
        f"   Done in {base_train_s:.2f}s | Q-table size={len(base_agent.q_table):,}"
    )
    for (side, opp), summary in base_eval.items():
        print(_format_eval_line(f"base {side} vs {opp}", summary))

    loophole_runs: list[dict[str, object]] = []
    print(f"\n4. Training loophole agent across {len(seeds)} seeds ({seeds})...")
    for seed in seeds:
        t_seed = time.perf_counter()
        cfg = TrainConfig(
            mode="3x4",
            num_games=num_games,
            alpha=alpha,
            eps_start=eps_start,
            eps_end=eps_end,
            log_every=log_every,
            seed=seed,
        )
        agent, logs = train_self_play(cfg)
        train_s = time.perf_counter() - t_seed
        agent.save(models_dir / f"loophole_seed_{seed}.pkl")

        eval_res = evaluate_agent(
            agent,
            mode="test",
            minimax_games=minimax_games,
            random_games=random_games,
            seed=1000 + seed,
        )
        print(
            f"\n   Seed {seed}: trained in {train_s:.2f}s | "
            f"Q-table={len(agent.q_table):,} | final O Q-gap={logs[-1].avg_o_q_gap:.3f}"
        )
        for (side, opp), summary in eval_res.items():
            print(_format_eval_line(f"seed {seed} {side} vs {opp}", summary))

        loophole_runs.append(
            {
                "seed": seed,
                "train_seconds": train_s,
                "q_table_size": len(agent.q_table),
                "logs": [asdict(entry) for entry in logs],
                "eval": _serialize_eval(eval_res),
            }
        )

    payload = {
        "solvers": solvers,
        "benchmark_10k_seconds": bench_s,
        "config": {
            "num_games": num_games,
            "alpha": alpha,
            "eps_start": eps_start,
            "eps_end": eps_end,
            "log_every": log_every,
            "seeds": seeds,
            "minimax_games": minimax_games,
            "random_games": random_games,
        },
        "baseline": {
            "seed": seeds[0],
            "train_seconds": base_train_s,
            "q_table_size": len(base_agent.q_table),
            "logs": [asdict(entry) for entry in base_logs],
            "eval": _serialize_eval(base_eval),
        },
        "loophole_runs": loophole_runs,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved experiment summary to {summary_path}")
    return payload


def reevaluate_saved(
    output_dir: Path,
    minimax_games: int,
    random_games: int,
) -> dict[str, object]:
    """Re-evaluate saved baseline and loophole models without re-training."""
    summary_path = output_dir / "summary.json"
    payload = json.loads(summary_path.read_text())
    models_dir = output_dir / "models"

    base_seed = payload["baseline"]["seed"]
    base_agent = QAgent.load(models_dir / f"baseline_seed_{base_seed}.pkl")
    base_eval = evaluate_agent(
        base_agent,
        mode="3x3",
        minimax_games=minimax_games,
        random_games=random_games,
        seed=100 + base_seed,
    )
    payload["baseline"]["eval"] = _serialize_eval(base_eval)
    print("Baseline re-evaluated:")
    for (side, opp), summary in base_eval.items():
        print(_format_eval_line(f"base {side} vs {opp}", summary))

    for run in payload["loophole_runs"]:
        seed = run["seed"]
        agent = QAgent.load(models_dir / f"loophole_seed_{seed}.pkl")
        eval_res = evaluate_agent(
            agent,
            mode="test",
            minimax_games=minimax_games,
            random_games=random_games,
            seed=1000 + seed,
        )
        run["eval"] = _serialize_eval(eval_res)
        print(f"\nSeed {seed} re-evaluated:")
        for (side, opp), summary in eval_res.items():
            print(_format_eval_line(f"seed {seed} {side} vs {opp}", summary))

    summary_path.write_text(json.dumps(payload, indent=2))
    print(f"\nUpdated experiment summary at {summary_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Unbeatable Tic-Tac-Toe RL experiments.")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--games", type=int, default=500_000)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--minimax-games", type=int, default=1000)
    parser.add_argument("--random-games", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.benchmark_only:
        elapsed = benchmark_10k(alpha=args.alpha, seed=args.seeds[0])
        print(f"10,000 3x4 self-play games took {elapsed:.3f}s")
        print(f"Estimated 500,000 games (1 seed): {elapsed * 50:.1f}s")
        print(f"Estimated 1,000,000 games (1 seed): {elapsed * 100:.1f}s")
        return

    if args.eval_only:
        reevaluate_saved(
            output_dir=args.output_dir,
            minimax_games=args.minimax_games,
            random_games=args.random_games,
        )
        return

    run_all(
        num_games=args.games,
        alpha=args.alpha,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        log_every=args.log_every,
        seeds=args.seeds,
        minimax_games=args.minimax_games,
        random_games=args.random_games,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
