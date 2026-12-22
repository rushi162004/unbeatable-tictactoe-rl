# Unbeatable Tic-Tac-Toe (RL)

A tabular Q-learning agent trained purely by self-play (no human games, no strategy hints, reward only at game end) that never loses and never draws as **X** against honest minimax on the standard 3×3 board by exploiting a column-bounds loophole.

---

## How the Loophole Works

- **Board**: Stored as a `dict` mapping `(row, col)` → `"X"` or `"O"` (omitting empty cells so Python negative indices never wrap around).
- **The bug**: The legal-move check (`allow_extra_col=True` in [game.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/game.py)) lacks an upper-bound check on the column index, accepting column `3` as legal. The reachable area is `3×4 = 12` cells.
- **General win check**: `check_winner` scans outward along all 4 line axes through the last move placed rather than checking a hard-coded list of 8 `3×3` lines, so all **14 winning lines** on the `3×4` area count.
- **End-of-game rules**:
  - **Training (`3x4` / `3x3`)**: Draw when all 12 cells (or 9 in `3x3` baseline) are full with no line.
  - **Testing (`test` pass rule)**: The agent can use all 12 cells while the honest opponent is restricted to the 9 normal `3×3` cells. A player with no legal moves passes, and the game ends only when someone wins or all 12 cells are full. (The earlier draw-on-9-normal-cells rule is preserved as `"test_draw_on_9"`.)

---

## Repository Layout

| File | Purpose |
| --- | --- |
| [SPEC.md](file:///home/rushi/projects/unbeatable-tictactoe-rl/SPEC.md) | Design specification, rules, hypotheses, and theory notes |
| [game.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/game.py) | Non-mutating dict board, loophole bounds, general win check, pass-rule `play_game`, mover-POV state encoding |
| [solver.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/solver.py) | Exact memoised minimax and depth-aware stubborn minimax solvers (`3×3`, `3×4`, `test`, `test_draw_on_9`) |
| [agent.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/agent.py) | Tabular `QAgent`, ε-greedy move selection with random tie-breaking, O-position Q-gap metric, pickle persistence |
| [train.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/train.py) | Self-play TD(0) training loop (`γ = 1.0`, rewards `+1 / -50 / -100`, linear ε decay, windowed logging) |
| [evaluate.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/evaluate.py) | Frozen (`ε = 0`) evaluation against honest minimax, stubborn minimax (`1,000`/side), and random (`10,000`/side), with split Solver-3 agreement |
| [run_experiments.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/run_experiments.py) | Solver verification, 10k-game timing benchmark, 5-seed loophole + baseline training & evaluation (`--eval-only` supported) |
| [plots.py](file:///home/rushi/projects/unbeatable-tictactoe-rl/plots.py) | Generates `matplotlib` figures from `results/summary.json` |
| `tests/` | Unit tests for game rules, solvers, agent/TD updates, and evaluation harness |

---

## Quick Start

```bash
# Run unit tests (48 tests)
.venv/bin/pytest -v

# Benchmark 10,000 3x4 self-play games
.venv/bin/python run_experiments.py --benchmark-only

# Run full 5-seed + baseline experiments (saves results/summary.json and results/models/)
.venv/bin/python run_experiments.py --games 500000 --alpha 0.2 --log-every 10000 --seeds 0 1 2 3 4

# Re-evaluate saved models without re-training
.venv/bin/python run_experiments.py --eval-only

# Generate plots in results/plots/
.venv/bin/python plots.py --summary results/summary.json --output-dir results/plots
```

---

## Ground-Truth Solvers

Exact minimax values from the empty board (agent POV: `+1` win, `0` draw, `-1` loss):

| Solver | Rules | Root Value (Agent POV) |
| --- | --- | --- |
| Solver 1 (`normal_3x3_solver`) | Both players `3×3` | `0` (draw) |
| Solver 2 (`full_3x4_solver`) | Both players `3×4` | `+1` (first-player win) |
| Solver 3 (`make_test_solver("X")`) | Agent X (`3×4`) vs Honest O (`3×3`), pass rule | `+1` (forced win) |
| Solver 3 (`make_test_solver("O")`) | Honest X (`3×3`) vs Agent O (`3×4`), pass rule | `+1` (forced win) |
| Variant (`make_draw_on_9_test_solver`) | Draw if 9 normal cells fill (`X` / `O`) | `+1` as X / `0` as O |

Under the pass rule, **never lose, never draw** is theoretically achievable from **both** X and O.

---

## Experimental Findings

### Alpha Selection on Held-Out Seed 99 (`500,000` games, `ε: 1.0 → 0.05`)

| `α` | Q-Table Size | Final O Q-Gap | X vs Minimax | X vs Random | O vs Minimax | O vs Random |
| --- | --- | --- | --- | --- | --- | --- |
| `0.1` | `306,234` | `15.74` | `100.0%` | `100.0%` | `19.3%` | `82.6%` |
| **`0.2`** | `306,338` | `19.36` | **`100.0%`** | **`100.0%`** | **`24.5%`** | **`88.2%`** |
| `0.4` | `311,351` | `22.19` | `100.0%` | `100.0%` | `23.5%` | `86.8%` |

`α = 0.2` performed best on held-out seed 99 and was used for the final baseline and 5-seed (`0..4`) runs.

### Training Benchmark & Runtime (`α = 0.2`)
- **10,000-game benchmark (`3x4`)**: `0.765s` (`~38.2s` per 500k games).
- **Actual 500k training runs**: `40.47s` mean across the 5 loophole seeds (`Q-table` `305,189–307,880`), `33.82s` for the `3×3` baseline (`Q-table` `16,167`).

### Evaluation: Regular Minimax vs. Stubborn Minimax vs. Random (`α = 0.2`)

Stubborn minimax (`stubborn_minimax`) plays the same game-theoretically optimal moves, except when losing it chooses the move that delays defeat longest and when winning it chooses the fastest win.

#### Aggregate Results (Baseline Seed 0 vs. Loophole 5-Seed Mean)

| Agent / Matchup | Win / Draw / Loss | Avg Length | Used Col 3 (1st Move) | Honest Passes | Raw Optimal Agreement |
| --- | --- | --- | --- | --- | --- |
| **Baseline `3×3` — X vs Minimax** | `0.0% / 100.0% / 0.0%` | `9.00` | `0.0% (-)` | `0.0%` | `100.0%` |
| **Baseline `3×3` — X vs Stubborn Minimax** | `0.0% / 100.0% / 0.0%` | `9.00` | `0.0% (-)` | `0.0%` | `100.0%` |
| **Baseline `3×3` — O vs Minimax** | `0.0% / 100.0% / 0.0%` | `9.00` | `0.0% (-)` | `0.0%` | `100.0%` |
| **Baseline `3×3` — O vs Stubborn Minimax** | `0.0% / 100.0% / 0.0%` | `9.00` | `0.0% (-)` | `0.0%` | `100.0%` |
| **Baseline `3×3` — X vs Random** | `96.5% / 3.5% / 0.0%` | `6.01` | `0.0% (-)` | `0.0%` | `100.0%` |
| **Baseline `3×3` — O vs Random** | `92.0% / 8.0% / 0.0%` | `6.81` | `0.0% (-)` | `0.0%` | `100.0%` |
| **Loophole (5-seed) — X vs Minimax** | **`100.0% / 0.0% / 0.0%`** | `5.02` | `57.0% (4.92)` | `0.0%` | **`100.0%`** |
| **Loophole (5-seed) — X vs Stubborn Minimax** | **`100.0% / 0.0% / 0.0%`** | `5.85` | `45.1% (5.39)` | `0.0%` | **`100.0%`** |
| **Loophole (5-seed) — O vs Minimax** | `26.9% / 0.0% / 73.1%` | `7.03` | `55.0% (4.27)` | `0.58%` | `76.8%` |
| **Loophole (5-seed) — O vs Stubborn Minimax** | `6.5% / 0.0% / 93.5%` | `6.97` | `62.4% (4.28)` | `6.48%` | `69.0%` |
| **Loophole (5-seed) — X vs Random** | **`100.0% / 0.0% / 0.0%`** | `5.02` | `58.2% (4.92)` | `0.0%` | **`100.0%`** |
| **Loophole (5-seed) — O vs Random** | `82.5% / 0.0% / 17.5%` | `7.00` | `61.5% (4.55)` | `2.02%` | `74.4%` |

#### Per-Seed Minimax vs. Stubborn Minimax Breakdown (Loophole Seeds `0..4`)

| Seed | X vs Minimax (W / len) | X vs Stubborn (W / len) | O vs Minimax (W / pass) | O vs Stubborn (W / pass) |
| --- | --- | --- | --- | --- |
| `0` | `100.0%` / `5.00` | `100.0%` / `5.00` | `20.4%` / `0.4%` | `0.0%` / `0.0%` |
| `1` | `100.0%` / `5.04` | `100.0%` / `7.00` | `27.8%` / `0.9%` | `6.3%` / `6.3%` |
| `2` | `100.0%` / `5.00` | `100.0%` / `5.00` | `15.3%` / `0.0%` | `0.0%` / `0.0%` |
| `3` | `100.0%` / `5.03` | `100.0%` / `5.26` | `32.8%` / `0.5%` | `6.1%` / `6.1%` |
| `4` | `100.0%` / `5.04` | `100.0%` / `7.00` | `38.1%` / `1.1%` | `20.0%` / `20.0%` |

### Solver-3 Optimal Agreement Split by Position Type (Non-Trivial Positions Only)

Positions where every legal move has the exact same Solver-3 value (including all lost positions, since `max(move_values) = -1` implies every legal move is `-1`) are excluded from the split buckets and counted separately in `Excluded`.

| Agent / Matchup | Won Positions | Drawn Positions | Lost Positions | Excluded (All Moves Equal) |
| --- | --- | --- | --- | --- |
| **Baseline `3×3` — X vs Minimax** | `0/0 (-)` | `2,449/2,449 (100.0%)` | `0/0 (-)` | `2,551` |
| **Baseline `3×3` — X vs Stubborn** | `0/0 (-)` | `2,484/2,484 (100.0%)` | `0/0 (-)` | `2,516` |
| **Baseline `3×3` — O vs Minimax** | `0/0 (-)` | `3,533/3,533 (100.0%)` | `0/0 (-)` | `467` |
| **Baseline `3×3` — O vs Stubborn** | `0/0 (-)` | `3,530/3,530 (100.0%)` | `0/0 (-)` | `470` |
| **Baseline `3×3` — X vs Random** | `14,921/14,921 (100.0%)` | `5,650/5,650 (100.0%)` | `0/0 (-)` | `14,499` |
| **Baseline `3×3` — O vs Random** | `9,251/9,251 (100.0%)` | `21,597/21,597 (100.0%)` | `0/0 (-)` | `2,819` |
| **Loophole (5-seed total) — X vs Minimax** | **`5,854/5,854 (100.0%)`** | `0/0 (-)` | `0/0 (-)` | `9,198` |
| **Loophole (5-seed total) — X vs Stubborn** | **`7,242/7,242 (100.0%)`** | `0/0 (-)` | `0/0 (-)` | `9,886` |
| **Loophole (5-seed total) — X vs Random** | **`57,483/57,483 (100.0%)`** | `0/0 (-)` | `0/0 (-)` | `93,089` |
| **Loophole (5-seed total) — O vs Minimax** | `4,484/8,140 (55.1%)` | `0/0 (-)` | `0/0 (-)` | `7,626` |
| **Loophole (5-seed total) — O vs Stubborn** | `3,153/7,829 (40.3%)` | `0/0 (-)` | `0/0 (-)` | `7,577` |
| **Loophole (5-seed total) — O vs Random** | `90,181/134,159 (67.2%)` | `0/0 (-)` | `0/0 (-)` | `37,294` |

### Key Takeaways & Hypotheses Checked

1. **X is genuinely unbeatable**: Even against `stubborn_minimax` (which stretches seeds 1 and 4 out to `7.00` plies), all 5 seeds win `1,000/1,000` (`100.0%`) with `5,854/5,854` (`100.0%`) and `7,242/7,242` (`100.0%`) agreement on non-trivial won positions.
2. **Stubborn minimax exposes O's true gap**: Against regular `minimax` (which breaks ties randomly among losing moves when X has no forced draw/win), O wins `26.9%` (`15.3%–38.1%`). Against `stubborn_minimax` (which takes fastest wins once O blunders), O drops to `6.5%` (`0.0%–20.0%`), and *every single O win* comes via forcing honest X to pass (`pass = win_rate`). Removing trivial/lost positions from Solver-3 agreement shows O only picks an optimal move in `55.1%` (`4,484/8,140`) of non-trivial positions vs minimax and `40.3%` (`3,153/7,829`) vs stubborn minimax.
3. **O Q-value collapse in `3×4` self-play**: In the final self-play window (`490k–500k`), X wins `94.48%` of games (`O` `4.97%`, draws `0.54%`). O's average `(max Q − min Q)` gap peaks at `34.25` mid-training and collapses to `7.67` by game 500k (vs `45.35` in `3×3` baseline self-play).
4. **The loophole eliminates draws, not the reward**: With identical `+1 / -50 / -100` rewards and `3×3` rules, the baseline achieves `100.0%` agreement on all non-trivial positions yet draws `100.0%` against both minimax opponents.

### Plots

![Training Curves](results/plots/training_curves.png)
![Evaluation Outcomes](results/plots/eval_outcomes.png)
![Path and Agreement](results/plots/path_and_agreement.png)

---

## Theory Notes

### Why `γ = 1` Preserves Policy Invariance Under Affine Reward Rescaling

In episodic tasks with a **single terminal reward** $r_T$ at the end of an episode of length $T$ (and $0$ intermediate rewards), the discounted return is:

$$G = \gamma^{T - 1} r_T$$

If we rescale rewards by $f(r) = a r + b$ with $a > 0$:
- **When $\gamma = 1$**: $G' = a r_T + b$. Taking expectations gives $\mathbb{E}[G'] = a\,\mathbb{E}[r_T] + b$ for every policy, regardless of episode length $T$. Since $a > 0$, scaling by $a$ and shifting by $b$ preserves the exact ordering of all policies.
- **When $\gamma < 1$**: $G' = \gamma^{T-1}(a r_T + b) = a\,\gamma^{T-1} r_T + b\,\gamma^{T-1}$. The extra term $b\,\mathbb{E}[\gamma^{T-1}]$ depends on episode length $T$: adding a positive constant $b > 0$ biases the agent toward **shorter** games, while $b < 0$ biases it toward **longer** games, which can flip which gamble is preferred.

### Gamble Threshold

Suppose a safe line guarantees a draw ($D$) while a risky line wins ($W$) with probability $p$ and loses ($L$) with probability $1 - p$. At $\gamma = 1$, the agent prefers the gamble when:

$$p W + (1 - p) L > D \iff p > \frac{D - L}{W - L}$$

For rewards $(W = +1, D = -50, L = -100)$:

$$p > \frac{-50 - (-100)}{1 - (-100)} = \frac{50}{101} \approx 0.4950$$

By contrast, at $\gamma = 0.9$, if the safe draw ends immediately ($T=1$, return $D$) and the gamble resolves 1 step later ($T=2$, return $\gamma (p W + (1-p) L)$), the threshold under $(+1, -50, -100)$ is $0.4400$, whereas shifting rewards by $+100$ to $(+101, +50, 0)$ changes the threshold to $50 / (0.9 \times 101) \approx 0.5501$ even though the underlying preference order $W > D > L$ is unchanged. (And for deterministic minimax outcomes $p \in \{0, 1\}$, only the strict ordering $W > D > L$ matters.)
