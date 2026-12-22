"""Tests verifying web JS state encoding matches Python game.to_mover_view."""

import json
import re
import subprocess
from pathlib import Path

from export_policy import encode_state_key
from game import to_mover_view

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


def _extract_js_from_html() -> str:
    html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>([\s\S]*?)</script>", html)
    assert match is not None, "Could not find <script> block in docs/index.html"
    return match.group(1)


def test_js_state_encoding_matches_python_to_mover_view():
    js_code = _extract_js_from_html()

    sample_boards = [
        {},
        {(1, 1): "X"},
        {(0, 0): "X", (1, 3): "O"},
        {(2, 3): "X", (0, 2): "O", (1, 0): "X", (2, 1): "O"},
        {
            (2, 2): "X",
            (0, 0): "O",
            (1, 3): "X",
            (0, 3): "O",
            (1, 1): "X",
        },
    ]

    # Build JS payload evaluating each board for both X and O using the actual HTML script.
    test_cases = []
    for board in sample_boards:
        js_board = {f"{r},{c}": mark for (r, c), mark in board.items()}
        for mover in ("X", "O"):
            test_cases.append({"board": js_board, "mover": mover})

    runner = f"""
const vm = require("vm");
const sandbox = {{
  module: {{ exports: {{}} }},
  exports: {{}},
  console,
  Math,
  Object,
  Array,
  Number,
  String,
  Set,
}};
sandbox.module.exports = sandbox.exports;
vm.runInNewContext({json.dumps(js_code)}, sandbox);
const {{ toMoverView, encodeStateKey }} = sandbox.module.exports;
const cases = {json.dumps(test_cases)};
const out = cases.map(({{ board, mover }}) => {{
  const mv = toMoverView(board, mover);
  return {{ moverView: mv, key: encodeStateKey(mv) }};
}});
process.stdout.write(JSON.stringify(out));
"""

    proc = subprocess.run(
        ["node", "-e", runner],
        check=True,
        capture_output=True,
        text=True,
    )
    js_results = json.loads(proc.stdout)

    idx = 0
    for board in sample_boards:
        for mover in ("X", "O"):
            py_view = to_mover_view(board, mover)
            expected_view = [[[r, c], role] for (r, c), role in py_view]
            expected_key = encode_state_key(py_view)

            assert js_results[idx]["moverView"] == expected_view
            assert js_results[idx]["key"] == expected_key
            idx += 1


def test_exported_policy_json_under_5mb_and_preserves_opening_argmax():
    policy_path = DOCS_DIR / "policy.json"
    assert policy_path.exists()
    assert policy_path.stat().st_size <= 5_000_000

    data = json.loads(policy_path.read_text(encoding="utf-8"))
    states = data["states"]
    empty_key = encode_state_key(to_mover_view({}, "X"))
    assert empty_key == "............"
    assert empty_key in states
    opening = states[empty_key]
    assert len(opening) == 12

    # Empty-board argmax in seed 4 must stay strictly inside the 3x3 (never col 3).
    best_q = max(opening.values())
    best_indices = [int(k) for k, v in opening.items() if v == best_q]
    assert best_indices
    assert all((idx % 4) < 3 for idx in best_indices)
