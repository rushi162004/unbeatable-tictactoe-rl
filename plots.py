"""Generate matplotlib figures from saved experiment summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_training_curves(summary: dict, out_dir: Path) -> Path:
    runs = summary["loophole_runs"]
    baseline_logs = summary["baseline"]["logs"]

    games = np.array([entry["game"] for entry in runs[0]["logs"]])
    x_wins = np.array([[e["x_win_rate"] for e in r["logs"]] for r in runs]) * 100
    o_wins = np.array([[e["o_win_rate"] for e in r["logs"]] for r in runs]) * 100
    draws = np.array([[e["draw_rate"] for e in r["logs"]] for r in runs]) * 100
    o_gaps = np.array([[e["avg_o_q_gap"] for e in r["logs"]] for r in runs])

    base_games = np.array([e["game"] for e in baseline_logs])
    base_draws = np.array([e["draw_rate"] for e in baseline_logs]) * 100
    base_o_gaps = np.array([e["avg_o_q_gap"] for e in baseline_logs])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: Self-play outcomes (loophole mean +/- min-max across 5 seeds)
    ax = axes[0]
    for arr, label, color in (
        (x_wins, "3x4 X win %", "#1f77b4"),
        (o_wins, "3x4 O win %", "#ff7f0e"),
        (draws, "3x4 Draw %", "#2ca02c"),
    ):
        mean = arr.mean(axis=0)
        ax.plot(games / 1000, mean, label=label, color=color, linewidth=2)
        ax.fill_between(games / 1000, arr.min(axis=0), arr.max(axis=0), color=color, alpha=0.18)
    ax.plot(
        base_games / 1000,
        base_draws,
        label="3x3 Baseline Draw %",
        color="#555555",
        linestyle="--",
        linewidth=1.5,
    )
    ax.set_title("Self-Play Outcomes Over Training")
    ax.set_xlabel("Training Games (thousands)")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: Average O-position Q-value gap
    ax = axes[1]
    gap_mean = o_gaps.mean(axis=0)
    ax.plot(games / 1000, gap_mean, label="3x4 Loophole (5 seeds)", color="#9467bd", linewidth=2)
    ax.fill_between(
        games / 1000, o_gaps.min(axis=0), o_gaps.max(axis=0), color="#9467bd", alpha=0.2
    )
    ax.plot(
        base_games / 1000,
        base_o_gaps,
        label="3x3 Baseline",
        color="#555555",
        linestyle="--",
        linewidth=1.5,
    )
    ax.set_title("Avg (max Q - min Q) at O Positions")
    ax.set_xlabel("Training Games (thousands)")
    ax.set_ylabel("Q-Value Gap")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 3: Q-table growth
    ax = axes[2]
    q_sizes = np.array([[e["q_table_size"] for e in r["logs"]] for r in runs])
    base_q_sizes = np.array([e["q_table_size"] for e in baseline_logs])
    ax.plot(games / 1000, q_sizes.mean(axis=0), label="3x4 Loophole (mean)", color="#d62728", linewidth=2)
    ax.plot(base_games / 1000, base_q_sizes, label="3x3 Baseline", color="#555555", linestyle="--", linewidth=1.5)
    ax.set_title("Q-Table State-Action Entries")
    ax.set_xlabel("Training Games (thousands)")
    ax.set_ylabel("Entries")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    dest = out_dir / "training_curves.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def _save_eval_outcomes(summary: dict, out_dir: Path) -> Path:
    runs = summary["loophole_runs"]
    base_eval = summary["baseline"]["eval"]
    matchups = [
        "X_vs_minimax",
        "X_vs_stubborn_minimax",
        "O_vs_minimax",
        "O_vs_stubborn_minimax",
        "X_vs_random",
        "O_vs_random",
    ]
    labels = [
        "X vs\nMinimax",
        "X vs\nStubborn",
        "O vs\nMinimax",
        "O vs\nStubborn",
        "X vs\nRandom",
        "O vs\nRandom",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    x = np.arange(len(matchups))
    width = 0.25

    # Left: Loophole (mean across 5 seeds)
    ax = axes[0]
    for idx, (metric, title, color) in enumerate(
        (
            ("win_rate", "Win %", "#2ca02c"),
            ("draw_rate", "Draw %", "#7f7f7f"),
            ("loss_rate", "Loss %", "#d62728"),
        )
    ):
        vals = [
            np.mean([r["eval"][m][metric] for r in runs]) * 100 for m in matchups
        ]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=title, color=color)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.5,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_title("Loophole Agent (5-Seed Mean, Pass-Rule Test)")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Outcome Rate (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Right: 3x3 Baseline
    ax = axes[1]
    for idx, (metric, title, color) in enumerate(
        (
            ("win_rate", "Win %", "#2ca02c"),
            ("draw_rate", "Draw %", "#7f7f7f"),
            ("loss_rate", "Loss %", "#d62728"),
        )
    ):
        vals = [base_eval[m][metric] * 100 for m in matchups]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=title, color=color)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.5,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_title("3x3 Baseline Agent (No Loophole)")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    dest = out_dir / "eval_outcomes.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def _save_path_and_agreement(summary: dict, out_dir: Path) -> Path:
    runs = summary["loophole_runs"]
    matchups = [
        "X_vs_minimax",
        "X_vs_stubborn_minimax",
        "O_vs_minimax",
        "O_vs_stubborn_minimax",
        "X_vs_random",
        "O_vs_random",
    ]
    labels = [
        "X vs\nMinimax",
        "X vs\nStubborn",
        "O vs\nMinimax",
        "O vs\nStubborn",
        "X vs\nRandom",
        "O vs\nRandom",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(matchups))

    # Left: Solver-3 optimal move agreement per matchup (mean + individual seeds)
    ax = axes[0]
    means = [np.mean([r["eval"][m]["optimal_agreement_rate"] for r in runs]) * 100 for m in matchups]
    ax.bar(x, means, width=0.5, color="#1f77b4", alpha=0.75, label="5-seed mean")
    for r in runs:
        pts = [r["eval"][m]["optimal_agreement_rate"] * 100 for m in matchups]
        ax.scatter(x, pts, color="#111111", s=24, zorder=3)
    ax.set_title("Optimal-Move Agreement with Solver 3")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Agreement (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)

    # Right: Column-3 usage & pass rates
    ax = axes[1]
    width = 0.32
    col3_rates = [np.mean([r["eval"][m]["col3_usage_rate"] for r in runs]) * 100 for m in matchups]
    pass_rates = [np.mean([r["eval"][m]["pass_game_rate"] for r in runs]) * 100 for m in matchups]
    ax.bar(x - width / 2, col3_rates, width, label="Used Col 3 (%)", color="#ff7f0e")
    ax.bar(x + width / 2, pass_rates, width, label="Honest Pass Occurred (%)", color="#9467bd")
    ax.set_title("Loophole Exploitation & Honest Passes")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Games (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    dest = out_dir / "path_and_agreement.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def generate_all_plots(summary_path: Path, out_dir: Path) -> list[Path]:
    """Generate all experiment plots and return their file paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(summary_path.read_text())
    return [
        _save_training_curves(summary, out_dir),
        _save_eval_outcomes(summary, out_dir),
        _save_path_and_agreement(summary, out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment plots.")
    parser.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    paths = generate_all_plots(args.summary, args.output_dir)
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
