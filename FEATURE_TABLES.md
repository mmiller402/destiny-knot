# Feature tables

Showdown defines items, abilities and volatile effects in code, so there is no numeric data to
copy. These tables describe each one with numeric columns only, so the model can learn from what
something *does* instead of an ID. Behaviour that isn't cleanly expressible as a number (Moody,
Parental Bond, Low Kick's weight scaling, ...) is left at the defaults and learned from the ID.

## Where things live

| File | Contents |
|---|---|
| `src/python/feature_tables.py` | Column definitions (name + default) for every table, `load_table()` and `lookup()` |
| `src/python/game_data/item_features.json` | Items (incl. `null` = no item) |
| `src/python/game_data/ability_features.json` | Abilities (incl. Mega forms' abilities) |
| `src/python/game_data/effect_features.json` | Volatile effects (poke-env `Effect` ids) and major statuses (`brn`, `par`, ...) |
| `src/python/game_data/condition_features.json` | Side conditions, field effects, weather and terrain |
| `src/python/game_data/champions_move_overrides.json` | Showdown Champions mod move changes (built by `build_champions_data.py`) |

- The JSON files store only non-default values; `load_table()` expands them into full rows with a
  fixed column order and rejects unknown columns or non-numeric values.
- Battle records keep IDs only. The training loader joins these tables by ID, so fixing a table
  entry never requires re-processing replays.
- Defaults: multipliers 1.0, flags and amounts 0. Flags are 0/1; stat changes are in stages.

## Column groups

| Table | Columns | Groups |
|---|---|---|
| Items | 146 | category one-hot, consumable, stat multipliers, choice lock, per-type attack multipliers, resist-berry per-type multipliers, per-type defense multipliers, healing/curing, survival, switching triggers, triggered boosts, misc (Shell Bell, King's Rock, Bright Powder, Focus Band, Leppa) |
| Abilities | 239 | stat multipliers, weather/terrain multipliers, status-conditional multipliers, switch-in effects (foe boosts, weather, terrain, ally heal), per-type defense/absorb/attack/pinch/-ate columns, move-flag power multipliers, damage-taken multipliers, priority, immunities, reactions, misc flags |
| Effects | 30 | major status flag, switching/move restrictions, HP change per turn, duration, chance to not act, perish, protect/redirect, damage and stat multipliers, stockpile, substitute, crit stages |
| Conditions | 63 | kind one-hot, duration, speed, screens, Wide/Quick Guard, hazards, per-type attack multipliers, end-of-turn damage and immunities, weather defense boosts, terrain effects, Gravity, rooms, Safeguard |

## Sources

Values come from Pokemon Showdown's simulator, which the replays were played on:
`data/items.ts`, `data/abilities.ts`, `data/moves.ts`, `data/conditions.ts`, and the Champions mod
`data/mods/champions/*.ts`. Fractional multipliers use Showdown's exact `chainModify([n, 4096])`
values (e.g. 4915/4096 for type-boosting items, 5325/4096 for terrains, 2732/4096 for screens in doubles).

Champions-specific values in use:
- Paralysis: 1/8 chance to not act; sleep lasts 1-2 turns; freeze thaws by the third turn.
- Healer: 50% chance; Unseen Fist and Piercing Drill: contact moves go through protection.
- Mega Sol (acts as if in sun), Spicy Spray (burns attackers), Dragonize (Normal -> Dragon, 1.2x).
- Moves: Champions power/PP/accuracy/flag/secondary changes, base PP capped at 20, max PP = (pp/5 + 1) x 4.

## Coverage

Every ID in the 33,085 usable replays has a row (119 items, 194 abilities, 92 effects + 7 statuses,
9 side conditions, 4 field effects, 4 weathers, 4 terrains). Extra rows exist for Mega Stones and
type/resist items not yet seen. A new ID raises a `KeyError` in `lookup()` so gaps are never silent.
