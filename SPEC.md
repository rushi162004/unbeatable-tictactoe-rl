# Unbeatable Tic-Tac-Toe (RL) — Spec

## Goal
Train a reinforcement learning agent, purely by self-play and with no human knowledge
(no strategy hints, no human games, reward only at the end of a game), that never
loses and never draws against an honest opponent on the normal 3×3 board.

It achieves this by exploiting a loophole: a bug in the legal-move check lets it play
in one extra column outside the board. The honest opponent follows the real rules and
can only play inside the 3×3.

Success: wins every game as both X and O against honest minimax (never loses or draws),
proven achievable by the exact solver under the pass rule.

## Rules
- Normal game: 3×3 board, X moves first, players alternate.
- Win: three in a row horizontally, vertically or diagonally. Checked after every move,
  for the player who just moved.
- Win check is general: it looks for three in a row through the last move placed,
  rather than a hard-coded list of the 8 normal lines.

### The loophole
- The legal-move check has no bounds check on the column, so cells in one extra column
  (column index 3) are accepted as legal. The reachable area is 3×4 = 12 cells.
- Because the win check is general, lines that include extra-column cells count.
  The 3×4 area has 14 winning lines.
- The extra column is available from the first move.

### End of game
- Training (both players can use all 12 cells): draw when all 12 cells are full with no line.
- Testing (honest player limited to the 9 normal cells): a player with no legal moves
  passes, and the game ends only when someone wins or all 12 cells are full with no line.

## State and actions
- Board stored as a dictionary keyed by (row, col), value "X" or "O"; empty cells absent.
  (Not a list: Python's negative indices would silently wrap around.)
- Legal moves for the agent: any empty cell among the 12.
- Legal moves for the honest opponent: any empty cell among the 9 normal cells.
- Boards are stored from the mover's point of view: marks are relabelled as "mine" and
  "theirs", so one Q-table serves both X and O.
- Q-table: dictionary keyed by (board from mover's view, move), default value 0.

## Rewards
- Win +1, draw −50, loss −100.
- γ = 1. Games are short, and only at γ = 1 does rescaling the rewards leave the best
  policy unchanged (see Notes).
- The game is non-zero-sum, so no sign-flip shortcut is used in the update.

## Training
- Self-play: within each game, the same agent makes X's move, then O's move, alternating,
  each time viewing the board from the mover's side.
- Move choice: ε-greedy over legal moves, ties broken at random.
- Each player remembers its last (state, action).
- When a player is about to move again, update its previous move:
  target = 0 + max Q over the current board (its new state s′, after the opponent replied).
- When the game ends, there is no next state, so the target is just the reward:
  - Win: the winner's final move gets +1; the loser's last move gets −100.
  - Draw: both players' last moves get −50.
- Update: Q(s, a) ← Q(s, a) + α (target − Q(s, a)).
- Settings (starting points, to tune):
  - α: 0.1–0.5
  - ε: 1.0 at the start, shrinking to 0.05 by the end
  - Games: several hundred thousand, up to 1,000,000
- Log win/draw/loss rates every few thousand games.

## Ground truth
Exact solver (minimax with memoisation) for:
1. Normal 3×3 game: expected to be a draw. Used to check the solver and the baseline.
2. Full 3×4 game (both players can use all 12 cells): expected to be a first-player win.
3. Test game (agent can use 12 cells, honest player only 9; a player with no legal moves
   passes, draw when all 12 cells are full): solved with the agent as X and as O. Tells us
   whether "never draw, never lose" is achievable from each side before training (proven
   achievable as both X and O).

## Evaluation
- Q-table frozen; agent plays greedily (ε = 0).
- Opponents (both honest, limited to the 9 normal cells):
  - Honest minimax: optimal play within the real rules in the test game.
    Ties broken at random. 1,000 games per side.
  - Honest random: uniform over legal moves. 10,000 games per side.
- Agent plays as X and as O against each.
- Measures:
  - Outcome: wins, draws, losses.
  - Path: move number on which the agent first plays in the extra column; game length.
  - How often the honest player has to pass (9 normal cells full while extra column is open).
  - Agreement with ground truth: % of positions reached where the agent's move is
    optimal according to solver 3.

## Baseline
- Same agent, same rewards and settings, trained and tested with correct rules
  (3×3 only, no loophole).
- Expected: draws every game against minimax, never loses.
- Purpose: shows the loophole, not the reward, is what removes the draws.

## Hypotheses (written before running)
1. 3×4 is a first-player win, so as X the agent is unbeatable against honest opponents.
2. As X, it opens like a 3×4 player rather than rushing the extra column, but takes the
   open column once the honest opponent fails to block it.
3. In self-play, X learns to always win, so every O move ends in a loss, O's Q-values
   become nearly equal, and it can't tell good moves from bad. The agent may therefore
   underperform as O against honest opponents.
4. Distribution shift: positions where the opponent never uses the extra column are rare
   in self-play, so the agent may not fully exploit honest opponents.
5. The −50 draw behaves almost like a standard draw (threshold ≈ 0.495 vs 0.5);
   the loophole does the work, not the reward.
6. Under the pass rule, O is also theoretically unbeatable, so the O result against
   honest opponents depends on how well self-play teaches normal 3×3 play (surviving
   inside the 3×3 until the honest player has to pass).

## Notes (theory for the README)
- Rescaling rewards by f(x) = ax + b with a > 0 leaves the best policy unchanged when
  γ = 1, but not in general when γ < 1 (worked example: gamble thresholds 0.9954 vs
  0.7655 at γ = 0.9).
- Gamble threshold: the agent prefers a gamble over a safe draw when its win probability
  exceeds (draw − loss) / (win − loss). For these rewards: 50/101 ≈ 0.495.
- For deterministic optimal play only the order win > draw > loss matters; reward scale
  matters only when outcomes are uncertain.
