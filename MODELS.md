# Destiny Knot model architecture

Two PyTorch networks share one set of entity encoders:

- **Team preview network**: picks leads and back from the 12 open team sheets, and estimates win chance.
- **Battle network**: picks an action for each active Pokemon, estimates win chance, predicts the
  opponent's actions, and guesses which unrevealed opponent Pokemon were brought.

Both are trained first by imitating human play from the replay dataset (DATASET.md), then used as
the policy prior and value estimate for Monte Carlo tree search (MCTS), AlphaZero-style.

## Decisions

| # | Decision | Choice |
|---|---|---|
| 1 | IDs | Each ID gets a small learned vector **alongside** its numeric feature row |
| 2 | Battle trunk | Transformer over Pokemon, field and side tokens |
| 3 | Networks | Separate team preview and battle networks sharing entity encoders |
| 4 | Doubles actions | Slot a chooses first; slot b sees slot a's choice |
| 5 | Labels | Train the policy on fully and partly observed actions; skip hidden, forced and no-decision slots (value training still uses every state) |
| 6 | Forfeits | A forfeit is a loss for the player who forfeited |
| 7 | Opponent modelling | Opponent action head + belief head; convert both players' sides of every replay |
| 8 | Team preview output | Leads in order (slot a, slot b); back as an unordered pair |
| 9 | Scaling | Per-column mean/std from the training data, applied in the loader |
| 10 | Ratings | Both players' ratings (with known flags) are inputs; at play time Destiny Knot's own rating is set high |

## Inputs and scaling

- Inputs are the dataset arrays joined with the feature tables by code (`dataset.feature_matrices`):
  moves (385 columns), items (147), abilities (240), effects and statuses (31), conditions (64).
- Every numeric input column is standardized with mean/std computed once over the training split and
  saved with the dataset (`data/dataset/stats/`). Columns with zero spread get std = 1. Flags stay 0/1.
- Unknown values arrive as 0 plus a `known` flag; the flag is always an input next to the value.
- Team-sheet order is arbitrary, so no slot-index embedding is used. Pokemon are told apart by their
  side (self / opponent) and position (active a / active b / bench / fainted / not brought / unknown).

## Entity encoders (shared)

Each returns a vector of width `d_model` (sizes are set during training).

| Encoder | Input | Notes |
|---|---|---|
| `MoveEncoder` | move feature row + move ID vector | static, cached per move code |
| `MoveStateEncoder` | `MoveEncoder` output + PP, PP known, max PP, last used, disabled | per Pokemon per move |
| `AbilityEncoder` / `ItemEncoder` | feature row + ID vector | item code 0 uses the `null` row |
| `EffectEncoder` | effect or status feature row + ID vector + count | used for volatile effects and major status |
| `ConditionEncoder` | condition feature row + ID vector (one ID table per kind) + turns / stacks | weather, terrain, field effects, side conditions |
| `SheetEncoder` | species ID vector, type vectors (summed), base stats, level-50 stat ranges, nature multipliers, weight, level, gender, `AbilityEncoder`, `ItemEncoder`, attention pooling over its 4 `MoveEncoder` outputs (padding masked), Mega form (same species/type/stat/ability inputs, with a present flag) | one per team-sheet Pokemon; reused by both networks |
| `BattlePokemonEncoder` | `SheetEncoder` output + knowledge (brought, revealed, position, known) + battle details: current form (species, types, base stats, stat ranges, Mega, ability, item, item lost), HP %, status (`EffectEncoder`), status counter, 7 boosts, active effects (attention pooling over up to 8, padding masked), first turn, protect counter, must recharge, preparing, last move (`MoveEncoder`) | battle details are zero when `known` = 0 |

## Team preview network

```
12 x SheetEncoder ──┐
context token ──────┼──► Transformer (team preview weights) ──► 12 Pokemon outputs + summary
 (ratings + flags)  ┘
```

Heads:
- **Leads** (pointer over own 6): query from the summary picks slot a; a second query that also sees
  the slot-a pick chooses slot b from the remaining 5.
- **Back** (pointer over the remaining 4, unordered): two picks; the loss sums both pick orders,
  `-log(P(x, y) + P(y, x))`. Rows whose back is unknown (`battle_tp_back_known` = 0) are skipped.
- **Value**: P(win) from the summary.
- **Opponent leads/back**: the same heads over the opponent's 6, trained on the opponent's actual
  leads and revealed back Pokemon.

## Battle network

```
12 x BattlePokemonEncoder ──┐
field token ────────────────┤   field token: weather, terrain, field effects (ConditionEncoder,
2 x side token ─────────────┼──► Transformer ──►  attention-pooled), turn, decision type, ratings + flags
summary token (learned) ────┘    side token: side conditions (pooled), Mega used
```

### Policy head (per active slot, 47 options)

Option vectors are built from the trunk outputs:

| Option index | Vector |
|---|---|
| 0 pass | learned pass vector |
| 1-6 switch | trunk output of the team-sheet Pokemon switched in |
| 7-26 move m on target t | MLP(acting Pokemon output, `MoveStateEncoder` output for move m, target vector, target-position vector) |
| 27-46 Mega + move | as above plus the acting Pokemon's Mega form vector and a Mega flag |

Target vector = trunk output of the Pokemon in that position (ally or opponent a/b), or a learned
"no target" vector for spread / self moves.

- Query = MLP(summary output, acting Pokemon output, partner's chosen-action vector). For slot a the
  partner vector is a learned "not chosen yet" vector; for slot b it is slot a's chosen option vector
  (the label during training, the sampled/searched action during play).
- Score = query · option / sqrt(d); illegal options (`decision_action_legal` = 0) are masked out; softmax.

### Other battle heads

- **Value**: P(win) from the summary output.
- **Opponent policy**: same option construction from the opponent's side, predicting the opponent's
  actions this turn from the POV player's information.
- **Belief**: for each opponent Pokemon not yet revealed, P(brought), used to fill in hidden
  information before MCTS searches.

## Losses

| Head | Target | Rows used |
|---|---|---|
| Battle policy | `-log p(label)` when the index is known; for a partly observed action, `-log` of the summed probability of the legal options consistent with what was seen (move, target, Mega) | `move` / `switch` kinds, and `hidden` actions whose move is named (e.g. blocked by Armor Tail). Skipped: other `hidden`, `forced`, `no_decision`, `forfeit`, and the rare labels the rebuilt mask calls illegal |
| Battle value | binary cross-entropy vs. `battle_won` | every decision |
| Team preview leads / back | pointer losses above | every battle (back only when known) |
| Team preview value | binary cross-entropy vs. `battle_won` | every battle |
| Opponent policy / leads / back | as for the player's heads | wherever the opponent's action is observed |
| Belief | binary cross-entropy vs. whether the Pokemon was brought (known by the end of the game) | unrevealed opponent Pokemon whose brought status is known by the end |

Forfeits need no special case: `battle_won` is already 0 for the player who forfeited.

## Search

Stage 1 (implemented, `src/python/search.py`): a one-turn matrix search at every start-of-turn
decision. Team preview and forced switches still sample from the networks.

| Choice | Setting |
|---|---|
| Engine | Pokemon Showdown's simulator (`champions` mod) in Node worker processes, `src/node/sim_worker.js` (~620 doubles turns/s per process; a battle is copied in ~1.2 ms) |
| Candidates | Top 8 joint actions per side from the policy heads: P(a) x P(b given a), slot b masked so the two slots can't switch to the same Pokemon or both Mega Evolve |
| Hidden back Pokemon | Up to 4 worlds sampled from the belief head (revealed Pokemon always included) |
| Hidden Stat Points | `heuristic_spread`: 32 in the nature's raised stat, 32 in Speed (base 80+) or HP, 2 in HP |
| Chance | 3 random seeds per action pair (damage rolls, crits, accuracy, secondary effects) |
| Evaluation | The position after the simulated turn is fed into a copy of the live poke-env battle and scored by the value head (a finished battle scores 1 / 0), so it is encoded exactly as in training |
| Solving | Each world's payoff table is solved by regret matching; strategies are averaged over worlds and our joint action is sampled from the result |
| Budget | 10 s per decision (`--search-time`); typical searches take 0.5-3 s with 8 workers |

How a world is built: a fresh simulator battle with our exact team (from the team file) and the
opponent's open team sheet, active Pokemon first, then HP, status (with counters), boosts, items,
abilities, PP, Mega Evolution, volatile effects (Taunt, Encore, Substitute, Perish Song, ...), side
conditions, weather, terrain and field effects are set to the observed values. Checked against 256
live decisions on a local server: our HP, species / Mega forms, opponent HP % and usable moves all
matched (0 mismatches).

With a hand-written HP-difference evaluation in place of the value head, the search won 14 of 14
best-of-3 sets (28 of 29 games) against a random-move player, versus 63% of games for the untrained
model alone. With the untrained value head every position scores ~0.5, so real strength needs a
trained checkpoint.

Next stages: deeper search (decoupled PUCT MCTS, 2-3 turns), searching forced switches and team
preview, and reusing simulator battles between turns.

## Dataset support (done, see DATASET.md)

1. Both players' sides of every replay are converted (`battle_pov`).
2. The opponent's observed actions are on each decision row (`decision_opp_action_*`), including
   `opponent_force_switch` rows where only the opponent replaces a Pokemon.
3. Belief labels: `battle_opp_brought_final`.
4. Per-column mean/std from the training split in `data/dataset/stats/`.
5. Train / validation / test split, 90 / 5 / 5 by best-of-3 set (`battle_split`).

## Code

| File | Contents |
|---|---|
| `src/python/model_data.py` | `ShardedDataset`: split rows, normalized batches (`battle_batch`, `team_preview_batch`), label sets for full / partial labels, belief labels; `feature_tables` (normalized feature matrices) |
| `src/python/models.py` | `ModelConfig`, `EntityEncoders`, `TeamPreviewNet`, `BattleNet`, `build_models` |
| `src/python/losses.py` | `battle_losses`, `team_preview_losses`, `total` |

Implementation notes:
- Content tokens go through a LayerNorm before the (small-initialized) side / token-type embeddings
  are added; without it the embeddings drowned out the per-example content and the value heads
  could not learn.
- The win-probability and belief heads are two-layer MLPs with a 128-unit hidden layer. (An
  earlier version passed them through a single hidden unit by mistake, which kept those losses from
  falling; `mlp()` now refuses hidden layers under 16 units.)
- Team preview back labels with one known and one unknown Pokemon are trained on "x was one of the
  back two" (summed over every possible partner), following the partial-label rule.
- Team preview conditional picks are scored for every possible earlier pick (6 x 6), so the losses
  can sum over unordered pairs and inference can rank all lead pairs at once.

## Left for training time

Layer widths and counts, attention heads, optimizer and schedule, and how strongly each loss is
weighted.
