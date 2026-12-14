"""
Turns the sharded NumPy dataset into normalized PyTorch batches for the models in models.py.

- Continuous arrays are standardized with the saved training-split stats; values that are not
  known / not present are set back to 0 so "unknown = 0" holds after normalization.
- Categorical arrays stay integer codes; the models look up the numeric feature rows.
- Action labels become label sets over the 47 options (see `action_label_sets`), so fully and
  partly observed actions share one loss.

Battle rows of a shard come in pairs: row 2k is one player's record of a replay and row 2k+1
the other player's (`ShardWriter` writes both records of a replay together, 2,000 per shard),
so the opponent's team preview labels are the partner row's labels.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dataset import STAT_FIELDS, feature_matrices, load_dataset_vocabs, load_shard, load_stats, shard_paths
from embed_state import ACTION_SPACE_SIZE

# Option index -> (move slot, target, mega); move slot -1 for pass / switch options
OPTION_MOVE_SLOT = np.full(ACTION_SPACE_SIZE, -1, dtype=np.int64)
OPTION_TARGET = np.zeros(ACTION_SPACE_SIZE, dtype=np.int64)
OPTION_MEGA = np.zeros(ACTION_SPACE_SIZE, dtype=np.int64)
for _index in range(7, ACTION_SPACE_SIZE):
    _offset = _index - 7
    OPTION_MEGA[_index] = _offset // 20
    OPTION_MOVE_SLOT[_index] = (_offset % 20) // 5
    OPTION_TARGET[_index] = (_offset % 5) - 2

SHEET_FIELDS = [
    "present", "species", "types", "base_stats", "stat_range", "nature", "nature_mult", "weight",
    "level", "gender", "ability", "item", "moves", "mega_present", "mega_species", "mega_types",
    "mega_base_stats", "mega_stat_range", "mega_ability", "mega_weight",
]  # fmt: skip


class Normalizer:
    """Standardizes continuous arrays with saved stats ({name: (mean, std)})."""

    def __init__(self, stats: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.stats = stats

    @classmethod
    def from_root(cls, root: Path) -> "Normalizer":
        return cls(load_stats(root))

    def __call__(self, name: str, values: np.ndarray, shard: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
        """Normalized float32 copy of shard[name][rows]; unknown / absent entries become 0."""
        mean, std = self.stats[name]
        out = (values.astype(np.float32) - mean) / std
        mask_name, feature_dims = STAT_FIELDS[name]
        if mask_name is not None:
            mask = np.asarray(shard[mask_name])[rows] != 0
            out *= mask.reshape(*mask.shape, *([1] * feature_dims))
        return out


def action_label_sets(shard: dict[str, np.ndarray], rows: np.ndarray, prefix: str, kinds) -> dict[str, np.ndarray]:
    """Label sets for the policy loss, per row and active slot:

    - `label_set` [N, 2, 47]: the options consistent with what was observed. A fully observed
      action is one option; a partly observed one (e.g. move known, target not) is every legal
      option that matches. The loss is -log of the summed probability of this set.
    - `label_weight` [N, 2]: 1 if the slot is trained on. Used: `move` / `switch` actions and
      `hidden` actions whose move is named; skipped: other hidden, forced, no-decision, forfeit,
      and labels the rebuilt legal mask calls illegal.
    - `partner_index` [N]: slot a's option when fully observed (teacher forcing for slot b), else -1.
    """
    get = lambda f: np.asarray(shard[f"decision_{prefix}_{f}"])[rows].astype(np.int64)
    kind, index, index_known = get("kind"), get("index"), get("index_known")
    move_slot, slot_known = get("move_slot"), get("move_slot_known")
    target, target_known = get("target"), get("target_known")
    mega, mega_known = get("mega"), get("mega_known")
    legal = get("legal").astype(bool)
    illegal = get("illegal_per_mask").astype(bool)

    observed_kind = np.isin(kind, [kinds.code("move"), kinds.code("switch")])
    named_hidden = (kind == kinds.code("hidden")) & (slot_known == 1)
    usable = (observed_kind | named_hidden) & ~illegal

    full = usable & (index_known == 1)
    label_set = np.zeros(legal.shape, dtype=bool)
    n, s = np.nonzero(full)
    label_set[n, s, index[n, s]] = True

    partial = usable & (index_known == 0) & (slot_known == 1)
    consistent = (
        legal
        & (OPTION_MOVE_SLOT[None, None, :] == move_slot[..., None])
        & ((target_known[..., None] == 0) | (OPTION_TARGET[None, None, :] == target[..., None]))
        & ((mega_known[..., None] == 0) | (OPTION_MEGA[None, None, :] == mega[..., None]))
    )
    label_set |= partial[..., None] & consistent

    weight = label_set.any(axis=-1).astype(np.float32)
    partner = np.where(full[:, 0], index[:, 0], -1)
    return {"label_set": label_set, "label_weight": weight, "partner_index": partner, "legal": legal}


@dataclass
class Split:
    """Rows of one split across shards: (shard number, row) pairs."""

    battle_rows: np.ndarray  # [N, 2]
    decision_rows: np.ndarray  # [M, 2]


class ShardedDataset:
    """Memory-mapped access to every shard plus normalization, for one dataset root."""

    def __init__(self, root: Path, progress: bool = False):
        self.root = root
        self.vocabs = load_dataset_vocabs(root)
        self.normalize = Normalizer.from_root(root)
        paths = shard_paths(root)
        self.shards = []
        for number, path in enumerate(paths):
            shard = load_shard(path)
            # Rows 2k / 2k+1 are the two sides of one replay: sides alternate 1, 2 (cheap check;
            # comparing every battle ID would read ~0.5 MB of text per shard)
            pov = np.asarray(shard["battle_pov"])
            ids = shard["battle_id"]
            if len(pov) % 2 or not (np.all(pov[0::2] != pov[1::2]) and ids[0] == ids[1] and ids[-1] == ids[-2]):
                raise ValueError(f"shard {number}: battle rows are not paired by replay")
            self.shards.append(shard)
            if progress and ((number + 1) % 25 == 0 or number + 1 == len(paths)):
                print(f"  opened {number + 1}/{len(paths)} shards", flush=True)

    def split(self, split_code: int) -> Split:
        battles, decisions = [], []
        for number, shard in enumerate(self.shards):
            in_split = np.asarray(shard["battle_split"]) == split_code
            b = np.nonzero(in_split)[0]
            d = np.nonzero(in_split[np.asarray(shard["decision_battle"])])[0]
            battles.append(np.stack([np.full_like(b, number), b], axis=1))
            decisions.append(np.stack([np.full_like(d, number), d], axis=1))
        return Split(np.concatenate(battles), np.concatenate(decisions))

    # -- batch building -----------------------------------------------------------------

    def team_preview_batch(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        """Batch of team preview examples for (shard, battle row) pairs."""
        parts = []
        for number in np.unique(rows[:, 0]):
            b = rows[rows[:, 0] == number, 1]
            parts.append(team_preview_arrays(self.shards[number], b, self.normalize))
        return to_torch(concat(parts))

    def battle_batch(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        """Batch of in-battle decisions for (shard, decision row) pairs."""
        parts = []
        for number in np.unique(rows[:, 0]):
            d = rows[rows[:, 0] == number, 1]
            parts.append(battle_arrays(self.shards[number], d, self.normalize, self.vocabs))
        return to_torch(concat(parts))


# ---------------------------------------------------------------------------
# Batch builders. They take any shard-like dict of arrays ('battle_*' / 'decision_*'),
# so live play can build the exact same inputs from an in-memory, one-battle "shard".
# ---------------------------------------------------------------------------


def sheet_arrays(shard: dict, battle_rows: np.ndarray, normalize: Normalizer) -> dict[str, np.ndarray]:
    out = {}
    for field in SHEET_FIELDS:
        name = f"battle_sheet_{field}"
        values = np.asarray(shard[name])[battle_rows]
        out[f"sheet_{field}"] = (
            normalize(name, values, shard, battle_rows) if name in STAT_FIELDS else values.astype(np.int64)
        )
    out["rating"] = normalize("battle_rating", np.asarray(shard["battle_rating"])[battle_rows], shard, battle_rows)
    out["rating_known"] = np.asarray(shard["battle_rating_known"])[battle_rows].astype(np.float32)
    out["won"] = np.asarray(shard["battle_won"])[battle_rows].astype(np.float32)
    out["format"] = np.asarray(shard["battle_format"])[battle_rows].astype(np.int64)
    return out


def team_preview_arrays(shard: dict, battle_rows: np.ndarray, normalize: Normalizer) -> dict[str, np.ndarray]:
    """Team preview inputs and labels; the opponent's labels are the partner row's (row ^ 1)."""
    part = sheet_arrays(shard, battle_rows, normalize)
    for who, r in (("", battle_rows), ("opp_", battle_rows ^ 1)):
        for field in ("leads", "back"):
            values = np.asarray(shard[f"battle_tp_{field}"])[r].astype(np.int64) - 1
            known = np.asarray(shard[f"battle_tp_{field}_known"])[r] == 1
            part[f"{who}tp_{field}"] = np.where(known, values, -1)
    return part


def battle_arrays(shard: dict, rows: np.ndarray, normalize: Normalizer, vocabs) -> dict[str, np.ndarray]:
    """In-battle inputs, action label sets and belief labels for decision rows."""
    b = np.asarray(shard["decision_battle"])[rows]
    part = sheet_arrays(shard, b, normalize)
    for key, values in shard.items():
        if not key.startswith("decision_") or "_action_" in key or key == "decision_battle":
            continue
        values = np.asarray(values)[rows]
        part[key[len("decision_") :]] = (
            normalize(key, values, shard, rows) if key in STAT_FIELDS else values.astype(np.int64)
        )
    for prefix, who in (("action", ""), ("opp_action", "opp_")):
        for name, value in action_label_sets(shard, rows, prefix, vocabs["action_kinds"]).items():
            part[f"{who}{name}"] = value
    # Belief labels: unrevealed opponent Pokemon whose brought status is known by game end
    final = np.asarray(shard["battle_opp_brought_final"])[b].astype(np.int64)
    brought = vocabs["brought"]
    revealed = np.asarray(shard["decision_revealed"])[rows][:, 1]
    part["belief_target"] = (final == brought.code("yes")).astype(np.float32)
    part["belief_weight"] = ((final != brought.code("unknown")) & (revealed == 0)).astype(np.float32)
    return part


def feature_tables(root: Path) -> dict[str, np.ndarray]:
    """Feature matrices aligned to vocabulary codes (row = code), normalized with the saved
    training-split table stats; these become fixed buffers inside the models."""
    return normalized_tables(load_dataset_vocabs(root), load_stats(root))


def normalized_tables(vocabs, stats) -> dict[str, np.ndarray]:
    tables = {}
    for name, (_, matrix) in feature_matrices(vocabs).items():
        mean, std = stats[f"table_{name}"]
        tables[name] = ((matrix - mean) / std).astype(np.float32)
    return tables


def concat(parts: list[dict]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def to_torch(batch: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in batch.items()}


def iterate_batches(rows: np.ndarray, batch_size: int, shuffle: bool, rng: np.random.Generator | None = None):
    """Yields row arrays of at most batch_size, shuffled across shards when asked."""
    order = (rng or np.random.default_rng()).permutation(len(rows)) if shuffle else np.arange(len(rows))
    for start in range(0, len(rows), batch_size):
        yield rows[order[start : start + batch_size]]
