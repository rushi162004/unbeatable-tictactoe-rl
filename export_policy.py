"""Export a trained QAgent's Q-table to docs/policy.json for static web play."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agent import QAgent
from game import LOOPHOLE_COLS, ROWS, Move, MoverView

MAX_BYTES = 5_000_000  # ~5 MB limit


def encode_state_key(state_view: MoverView) -> str:
    """Serialize a ``game.to_mover_view`` tuple into a 12-char mover-POV key.

    Cell ``(r, c)`` maps to index ``r * 4 + c``: ``'M'`` for ``'mine'``,
    ``'T'`` for ``'theirs'``, and ``'.'`` for empty.
    """
    grid = ["."] * (ROWS * LOOPHOLE_COLS)
    for (r, c), role in state_view:
        grid[r * LOOPHOLE_COLS + c] = "M" if role == "mine" else "T"
    return "".join(grid)


def _legal_moves_for_view(state_view: MoverView) -> list[Move]:
    occupied = {pos for pos, _ in state_view}
    return [
        (r, c)
        for r in range(ROWS)
        for c in range(LOOPHOLE_COLS)
        if (r, c) not in occupied
    ]


def build_policy_dict(
    agent: QAgent,
    top_k: int | None = None,
    decimals: int = 2,
) -> dict[str, dict[str, float]]:
    """Build ``{state_key: {cell_idx: q_value}}`` for every state in ``agent.q_table``.

    When ``top_k`` is None, all legal moves for each state are included.
    When ``top_k`` is set, keeps all tied best moves plus up to ``top_k`` highest-Q
    moves per state to keep the exported JSON under the size budget.
    """
    states_seen: dict[MoverView, dict[Move, float]] = defaultdict(dict)
    for (state_view, move), q_val in agent.q_table.items():
        states_seen[state_view][move] = q_val

    policy: dict[str, dict[str, float]] = {}
    for state_view, known_moves in states_seen.items():
        legal = _legal_moves_for_view(state_view)
        if not legal:
            continue

        raw_pairs = [(r * LOOPHOLE_COLS + c, known_moves.get((r, c), 0.0)) for r, c in legal]
        raw_max = max(q for _, q in raw_pairs)
        rnd_max = round(raw_max, decimals)
        step = 10 ** (-decimals)

        move_q_pairs = []
        for idx, raw_q in raw_pairs:
            q_val = round(raw_q, decimals)
            # Never let rounding turn a strictly sub-optimal move into a false argmax tie.
            if raw_q < raw_max and q_val >= rnd_max:
                q_val = round(rnd_max - step, decimals)
            move_q_pairs.append((idx, q_val))

        # Sort descending by Q-value, then by cell index for determinism.
        move_q_pairs.sort(key=lambda item: (-item[1], item[0]))

        if top_k is not None and len(move_q_pairs) > top_k:
            best_q = move_q_pairs[0][1]
            kept = [item for item in move_q_pairs if item[1] == best_q]
            for item in move_q_pairs:
                if len(kept) >= top_k:
                    break
                if item not in kept:
                    kept.append(item)
            move_q_pairs = kept

        state_key = encode_state_key(state_view)
        policy[state_key] = {str(idx): q for idx, q in move_q_pairs}

    return policy


def export_policy(
    model_path: Path,
    output_path: Path,
    max_bytes: int = MAX_BYTES,
) -> dict[str, object]:
    """Export ``model_path`` to ``output_path``, trimming to top moves if over ``max_bytes``."""
    agent = QAgent.load(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    full_policy = build_policy_dict(agent, top_k=None)
    payload_text = json.dumps(
        {
            "meta": {
                "source_model": model_path.name,
                "num_states": len(full_policy),
                "trimmed_top_k": None,
                "key_format": "12-char row-major (r*4+c): M=mine, T=theirs, .=empty",
            },
            "states": full_policy,
        },
        separators=(",", ":"),
    )
    size_bytes = len(payload_text.encode("utf-8"))
    used_top_k: int | None = None

    if size_bytes > max_bytes:
        for k in (6, 4, 3, 2, 1):
            trimmed = build_policy_dict(agent, top_k=k)
            candidate = json.dumps(
                {
                    "meta": {
                        "source_model": model_path.name,
                        "num_states": len(trimmed),
                        "trimmed_top_k": k,
                        "key_format": "12-char row-major (r*4+c): M=mine, T=theirs, .=empty",
                    },
                    "states": trimmed,
                },
                separators=(",", ":"),
            )
            cand_bytes = len(candidate.encode("utf-8"))
            payload_text = candidate
            size_bytes = cand_bytes
            used_top_k = k
            if cand_bytes <= max_bytes:
                break

    output_path.write_text(payload_text, encoding="utf-8")
    return {
        "model_path": str(model_path),
        "output_path": str(output_path),
        "num_states": len(full_policy),
        "trimmed_top_k": used_top_k,
        "size_bytes": size_bytes,
        "size_mb": size_bytes / (1024 * 1024),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export QAgent policy for static web app.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("results/models/loophole_seed_4.pkl"),
    )
    parser.add_argument("--output", type=Path, default=Path("docs/policy.json"))
    args = parser.parse_args()

    info = export_policy(args.model, args.output)
    print(
        f"Exported {info['num_states']:,} states from {info['model_path']} "
        f"to {info['output_path']} ({info['size_bytes']:,} bytes = {info['size_mb']:.2f} MiB, "
        f"trimmed_top_k={info['trimmed_top_k']})"
    )


if __name__ == "__main__":
    main()
