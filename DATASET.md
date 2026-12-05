# Dataset (sharded NumPy)

Built from `data/replay_data.json` by:

```bash
cd src/python
python logs_to_data.py                 # all replays -> data/dataset/
python logs_to_data.py --out <dir> --limit 300
```

The output directory must not already contain shards. Replays without natures on their
team sheets (before 2026-05-28) and replays with an Illusion user are skipped.

## Layout

```
data/dataset/
  vocab/<name>.npy                 vocabulary: names[code]; code 0 = none/padding, 1 = unknown
  shard_00000/battle_<field>.npy   one row per battle (2,000 battles per shard)
  shard_00000/decision_<field>.npy one row per in-battle decision
  shard_00001/...
```

- All files are plain `.npy`, so `np.load(path, mmap_mode="r")` memory-maps them (`dataset.load_shard`).
- Field names, shapes and dtypes are defined in `BATTLE_FIELDS` / `DECISION_FIELDS` in `src/python/dataset.py`.
- `decision_battle[i]` is the battle row (within the same shard) of decision `i`;
  `battle_decision_start` / `battle_decision_count` give each battle's decision rows.

## Conventions

- Side index 0 = the POV player, 1 = the opponent. Pokemon index 0-5 = team-sheet order.
  Action and team-preview slot numbers are 1-6 (0 = none).
- Unknown values are stored as 0 with a matching `*_known` flag (e.g. `decision_action_target_known`,
  `battle_tp_back_known`, `decision_known` for an unrevealed opponent Pokemon's battle details).
- Categorical values are vocabulary codes from the full Showdown / poke-env Gen 9 data, so codes
  stay stable as more replays are added.
- Numbers are raw (natural units): base stats, level-50 stat ranges, HP percent, turn counts,
  boost stages. Scaling happens in the training loader.

## Team preview (battle rows)

Input: `battle_sheet_*` for both sides (species, types, base stats, stat ranges, nature, ability,
item, moves, Mega form) and `battle_rating`. Labels: `battle_tp_leads`, `battle_tp_back`
(with `_known` flags).

## In-battle decisions (decision rows)

Input: field (weather, terrain, field effects), side conditions, and per Pokemon the knowledge
codes (`brought`, `revealed`, `position`, `known`) plus battle details (form, HP, status, boosts,
effects, PP, last move, ...). Labels per active slot: `decision_action_kind`, `_index` (0-46),
`_move_slot`, `_target`, `_mega`, `_switch_to`, `_reason`, and the rebuilt legal mask
`decision_action_legal` [2, 47].

## Joining numeric features

Records store IDs only; `dataset.feature_matrices(vocabs)` returns one matrix per vocabulary,
row = code:

```python
from pathlib import Path
from dataset import feature_matrices, load_dataset_vocabs, load_shard, shard_paths

root = Path("data/dataset")
vocabs = load_dataset_vocabs(root)
features = feature_matrices(vocabs)             # {"moves": (columns, matrix), "items": ..., ...}
shard = load_shard(shard_paths(root)[0])
move_features = features["moves"][1][shard["battle_sheet_moves"]]   # [B, 2, 6, 4, 385]
item_features = features["items"][1][shard["battle_sheet_item"]]    # [B, 2, 6, 147]
```

Tables: `moves` (built from Showdown's move data with Champions changes, `move_table.py`),
`items`, `abilities`, `effects`, `statuses`, `side_conditions`, `field_effects`, `terrains`,
`weathers` (curated, see FEATURE_TABLES.md). Each curated matrix has a final `has_row` column.
