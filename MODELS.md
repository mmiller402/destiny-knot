# Destiny Knot model architecture

Two PyTorch networks share one set of entity encoders:

- **Team preview network**: picks leads and back from the 12 open team sheets, and estimates win chance.
- **Battle network**: picks an action for each active Pokemon, estimates win chance, predicts the
  opponent's actions, and guesses which unrevealed opponent Pokemon were brought.

Both are trained by imitating human play from the replay dataset (DATASET.md), then used as the
policy prior and value estimate for search in Showdown's simulator (see "Search").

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
  information before searching.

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

A one-turn matrix search (`MatrixSearch` in `src/python/search.py`) runs at every start-of-turn
decision and every end-of-turn replacement (a fainted Pokemon being replaced). Team preview,
mid-turn switches (U-turn, Eject Button) and turns with Recharge / Struggle still sample from the
networks. Every pair of our top joint actions and the opponent's is played for one turn with
several random seeds; the positions are scored by the value head and each world's payoff table is
solved for a mixed strategy.

| Choice | Setting |
|---|---|
| Engine | Pokemon Showdown's simulator (`champions` mod) in Node worker processes, `src/node/sim_worker.js` (~620 doubles turns/s per process; a battle is copied in ~1.2 ms) |
| Hidden back Pokemon | Each world's back line is drawn from the belief head (revealed Pokemon always included); a world drawn again (same back line and Stat Points) isn't searched again but counts twice when the strategies are averaged, so worlds weigh in proportion to how likely they are |
| Hidden Stat Points | Sampled independently for every opponent Pokemon in every world, in proportion to usage, from the ladder's spreads for its species (its Mega form when it holds the stone) and nature: `data/spreads/<format>.json`, built by `fetch_spreads.py` from Smogon's usage statistics (Reg M-C Bo3, 1630+ rating, newest 2 months; pairs seen on 200+ teams; the most used spreads covering 90% of each pair's usage). Rarer pairs use `heuristic_spread`: 32 in the nature's raised stat, 32 in Speed (base 80+) or HP, 2 in the first of HP / Defense / Special Defense not maxed. |
| Legal options | Read from the simulator's own request for each side (`side_options`): usable moves and their targets, Mega Evolution, switches unless trapped, replacements. Ours are also checked against the live request |
| Candidates | Top 8 joint actions per side from the policy heads: P(a) x P(b given a) over the top 6 slot-a options; slot b can't switch to the same Pokemon, Mega Evolve as well, or pass when both slots must be replaced and a Pokemon is left |
| Evaluation | A simulated position is fed into a copy of the live poke-env battle (`after_turn`) and encoded exactly as in training; the value head scores it (a finished battle scores 1 / 0). Positions are evaluated in batches; slot b's policy reuses the trunk encoding from the first pass |
| Chance | 3 random seeds per action pair in the first pass (damage rolls, crits, accuracy, secondary effects); more for the deciding cells while time remains. Each batch of simulations shares its seeds across cells, so cells are compared under the same luck |
| Solving | Each world's payoff table is solved by regret matching (2,000 iterations); the opponent's candidates the simulator rejects in a world are dropped from its table |
| Choosing | Strategies are summed by joint action over worlds (weighted by how often each was drawn), and our joint action is sampled from the result |
| Using the time | A first pass (4 drawn worlds, 3 seeds per pair, ~1-3 s), then until the deadline the remaining time is shared equally between drawing more worlds (each searched in full) and adding 3 seeds at a time to the cells that decide a world: our and their options with at least 5% weight in the current solution, plus each side's 3 heaviest. Worlds stop being drawn after 20 repeats in a row (every likely world found). ~1,800 simulated turns in 12 s with 2 simulator processes |
| Budget | 30 s per decision (`--search-time`) while there's time; at most 10 s to replace a fainted Pokemon (`--switch-time`), a much smaller choice. Each world's solution is kept until a new simulation changes its table (solving is deterministic), so it is reused by the refinement step, the final mix and the live view. The search stops early enough to re-solve the worlds whose tables changed and label every world for the decision log before the deadline (both measured as it runs), since the choice is only sent after them. Every 2 s it reports the mix so far for the reasoning panel's live view, re-solving at most 0.1 s worth of changed worlds (heaviest first) for it. With Showdown's timer on (VGC: 7 min of Your Time per game, 55 s per turn, 90 s team preview), `timer.py` plans the game's remaining time, minus a 15 s reserve, over the decisions still expected (the 75th percentile for the number of Pokemon left, from 262 arena games), never under 3 s while the turn allows, and always 5 s inside the turn's own limit; under 1.5 s left, the bot plays from the networks |

Simulator details: a seed the simulator can't play (a crash) is left out of its cell. The built
battle starts with an empty log, and every copy gets a fresh one (Showdown's `Battle.fromJSON` reuses the snapshot's log array; without this, copies
appended to one shared log until Showdown's 1,000-line guard stopped them).

How a world is built: a fresh simulator battle with our exact team (from the team file) and the
opponent's open team sheet, active Pokemon first, then HP, status (with counters), boosts, items,
abilities, PP, Mega Evolution, volatile effects (Taunt, Encore, Substitute, Perish Song, ...), side
conditions, weather, terrain and field effects are set to the observed values; Pokemon that
already fainted are taken off Showdown's count of Pokemon left, so a simulated line that knocks out
the last ones ends the battle (without this, Showdown never ended such lines). Each side's count of
fainted Pokemon is set too (Last Respects; Supreme Overlord on switching in), an active Supreme
Overlord Pokemon gets the count from when it switched in, and every Pokemon gets the hits it has
taken from moves (Rage Fist). Mega Evolution comes from the battle's `-mega` messages, for both
sides: poke-env keeps the base species name after an opponent Mega Evolves (and turns Garchomp-Mega-Z
into Garchomp-Mega), so a Mega's ability is left to the simulator unless something changed it since.
Before these fixes (2026-12-14) every world simulated an opponent's Mega in its base form and
Last Respects / Supreme Overlord / Rage Fist as if nothing had fainted or been hit; on 2,286 arena
turns, big misses of the predicted win chance (off by 25 points or more) were 16% of turns with an
opponent Mega on the field against 9% otherwise. For a replacement
decision every fainted active Pokemon with a healthy teammate is flagged to switch, mid-turn, as in
a real battle. Checked against 256 live decisions on a local server: our HP, species / Mega forms,
opponent HP % and usable moves all matched (0 mismatches).

With a hand-written HP-difference evaluation in place of the value head, the matrix search won
14 of 14 best-of-3 sets (28 of 29 games) against a random-move player, versus 63% of games for the
untrained model alone.

Against the same trained model without search (`arena.py`, 20 best-of-3 sets at 10 s per
decision, teams swapping sides every set), the matrix search won 13 of 20 sets and 32 of 52 games
(62%, 95% interval 48-74%), measured before the Pokemon-left fix above.

Tried and removed: a decoupled-PUCT MCTS 3 turns deep (~1,700 simulations per 10 s decision,
one tree per simulator worker). Against the matrix search (after the fix, same setup) it drew
10-10 in sets and 22-24 in games (MCTS 48%, 95% interval 34-62%) while always using the full 10 s,
so the matrix search was kept. The teams decided almost every set (the side with
`teams/test_team.txt` won 19 of 20), so this run could not separate the two.

Opponent Stat Points from the ladder spread table vs the old fixed formula (both matrix search,
10 s, 40 best-of-3 sets on 3,639 MetaVGC Reg M-C teams, each pair of teams swapped between the
sides, after the Choice-lock fix): the table lost 15-25 in sets and 46-57 in games (table 45%, 95%
interval 35-54%). 60 more sets (seed 400, new team pairs; before the anytime search and the world
fixes): 26-34 in sets, 70-83 in games. All 100 sets: the table lost 41-59 in sets (p = 0.09) and
116-140 in games (table 45%, 95% interval 39-51%, p = 0.15). Not significant, but leaning towards
the formula; the table is still the default.

Comparing settings: `src/python/arena.py` plays two configurations against each other in
best-of-3 sets on the local server (see README).

Known issue in the networks' inputs (not fixed): the converted replays never mark a Pokemon as Mega
(`is_mega` is 0 for every slot, and its species / base stats stay the base form), because replays
have no requests and poke-env keeps the base species name after a Mega Evolution. In live play our
own Megas are marked (the request names the form), so the networks see them in a form they never
trained on; opponents' Megas look as in training.

Not searched yet: team preview. Not used yet for the opponent's Stat Points: exact spreads of
published teams that match the opponent's team sheet, and narrowing the spreads down during a battle
(turn order, damage dealt and taken).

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
| `src/python/search.py` | `SearchConfig`, `MatrixSearch`; worlds (`sample_worlds`, `build_world`), options from simulator requests (`side_options`), the batched `Evaluator`, `after_turn` |
| `src/python/spreads.py` | `SpreadTable` (the opponent spread table and sampling), `heuristic_spread` |
| `src/python/fetch_spreads.py` | Builds `data/spreads/<format>.json` from Smogon's monthly usage statistics |
| `src/python/simulator.py` | `SimPool` / `SimWorker`: the Node simulator processes |
| `src/node/sim_worker.js` | Showdown simulator behind a JSON-lines protocol: `build`, `step`, `drop` |
| `src/python/arena.py` | Plays two bot configurations against each other on the local server |
| `src/python/decision_log.py` | `DecisionLog`: one JSON line per decision (position, how it was chosen, the search's worlds, candidates, payoff tables and strategies), with options as readable labels |
| `src/python/show_decisions.py` | Prints decision logs, one line per decision or a turn in full |
| `src/python/reasoning_server.py` | Serves decision logs and saved replays to the reasoning panel, on 127.0.0.1 only |
| `src/userscript/destiny-knot-reasoning.user.js` | The reasoning panel (Tampermonkey userscript, also served on the local replay pages): win % chart, final mix, per-world payoff heatmap with per-cell simulated turns |
| `src/python/fetch_teams.py` | Downloads tournament teams with Stat Points (MetaVGC or VGC Multi Calc) into `data/teams/<source>-<regulation>/`, validated by `src/node/validate_teams.js` |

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
