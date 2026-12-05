# Dataset (sharded NumPy)

Replays are downloaded into `data/replays/<format>.jsonl` (one file per format: Reg M-A, M-B and
M-C best-of-3) by the scraper, then converted:

```bash
cd src/python
python scrape_logs.py                  # download new replays for every format (resumable)
python logs_to_data.py                 # all replay files -> data/dataset/
python logs_to_data.py --out <dir> --limit 300 --formats gen9championsvgc2026regmcbo3
```

`scrape_logs.py` keeps a checkpoint per format in `data/replays/scrape_state.json` and retries
failed downloads on the next run; `--full` re-walks every format's whole search history.

The output directory must not already contain shards. Replays without natures on their
team sheets (before 2026-05-28) and replays with an Illusion user are skipped. Every replay is
converted from **both players' sides** (one battle row each, `battle_pov` = 1 or 2); a replay is
either in the dataset with both records or not at all. Normalization stats are computed at the end.

## Layout

```
data/dataset/
  vocab/<name>.npy                 vocabulary: names[code]; code 0 = none/padding, 1 = unknown
  stats/<array>.mean.npy / .std.npy        normalization stats (training split only)
  stats/table_<vocab>.mean.npy / .std.npy  stats for the joined feature matrices
  shard_00000/battle_<field>.npy   one row per battle record (2,000 per shard)
  shard_00000/decision_<field>.npy one row per decision
  shard_00001/...
```

- All files are plain `.npy`, so `np.load(path, mmap_mode="r")` memory-maps them (`dataset.load_shard`).
- Field names, shapes and dtypes are defined in `BATTLE_FIELDS` / `DECISION_FIELDS` in `src/python/dataset.py`.
- `decision_battle[i]` is the battle row (within the same shard) of decision `i`;
  `battle_decision_start` / `battle_decision_count` give each battle's decision rows.

## Formats

`battle_format` is the replay's Showdown format as a code in the `formats` vocabulary
(Reg M-A, M-B, M-C best-of-3). All three use the same Champions mechanics (Reg M-B's Showdown mod
only changes which Pokemon and items are legal), so they share one dataset; filter on this field
to train on one regulation.

## Split

`battle_split`: 0 = train, 1 = validation, 2 = test, 90 / 5 / 5 by best-of-3 set (`battle_set_id`,
hashed). All games of a set and both sides of each game share a split, so a model is never evaluated
on players and teams it saw in the same set.

## Conventions

- Side index 0 = the POV player, 1 = the opponent. Pokemon index 0-5 = team-sheet order.
  Action and team-preview slot numbers are 1-6 (0 = none).
- Action targets are relative to the acting side: -1 / -2 = its own slot a / b, 1 / 2 = the other
  side's slot a / b, 0 = no target. This holds for both `action_*` and `opp_action_*`.
- Unknown values are stored as 0 with a matching `*_known` flag (e.g. `decision_action_target_known`,
  `battle_tp_back_known`, `decision_known` for an unrevealed opponent Pokemon's battle details).
- Categorical values are vocabulary codes from the full Showdown / poke-env Gen 9 data, so codes
  stay stable as more replays are added.
- Numbers are raw (natural units): base stats, level-50 stat ranges, HP percent, turn counts,
  boost stages. Normalize with the saved stats: `(value - mean) / std` (`dataset.load_stats`).

## Team preview (battle rows)

Input: `battle_sheet_*` for both sides (species, types, base stats, stat ranges, nature, ability,
item, moves, Mega form) and `battle_rating`. Labels: `battle_tp_leads`, `battle_tp_back`
(with `_known` flags). The opponent's leads/back are the other record's labels for the same replay.

Belief labels: `battle_opp_brought_final` [6] ('brought' codes) — which opponent Pokemon were brought,
as known by the end of the game (`unknown` when fewer than 4 were revealed).

## Decisions (decision rows)

`decision_type`: `turn` (start of a turn), `force_switch` (the POV player must send in a replacement),
or `opponent_force_switch` (only the opponent replaces; the POV player's actions are `no_decision`).

Input: field (weather, terrain, field effects), side conditions, and per Pokemon the knowledge
codes (`brought`, `revealed`, `position`, `known`) plus battle details (form, HP, status, boosts,
effects, PP, last move, ...).

Labels per active slot, for the POV player (`decision_action_*`) and the opponent
(`decision_opp_action_*`): `_kind`, `_index` (0-46), `_move`, `_move_slot`, `_target`, `_mega`,
`_switch_to`, `_reason`, and the rebuilt legal mask `_legal` [2, 47]. The opponent's mask is built
from the POV player's knowledge: switches to any opponent Pokemon not known to be left behind count.

## Joining numeric features

Records store IDs only; `dataset.feature_matrices(vocabs)` returns one matrix per vocabulary,
row = code:

```python
from pathlib import Path
from dataset import feature_matrices, load_dataset_vocabs, load_shard, load_stats, shard_paths

root = Path("data/dataset")
vocabs = load_dataset_vocabs(root)
features = feature_matrices(vocabs)             # {"moves": (columns, matrix), "items": ..., ...}
stats = load_stats(root)                        # {"table_moves": (mean, std), "decision_hp_percent": ...}
shard = load_shard(shard_paths(root)[0])
mean, std = stats["table_moves"]
move_features = (features["moves"][1][shard["battle_sheet_moves"]] - mean) / std   # [B, 2, 6, 4, 385]
```

Tables: `moves` (built from Showdown's move data with Champions changes, `move_table.py`),
`items`, `abilities`, `effects`, `statuses`, `side_conditions`, `field_effects`, `terrains`,
`weathers` (curated, see FEATURE_TABLES.md). Each curated matrix has a final `has_row` column.
Table stats are weighted by how often each ID occurs in the training split; 0/1 columns keep
mean 0 / std 1.
