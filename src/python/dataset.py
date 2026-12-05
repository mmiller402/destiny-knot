"""
Sharded NumPy dataset for Destiny Knot.

Layout (under data/dataset/ by default):

    vocab/<name>.npy              integer codes for every categorical value (see vocab.py)
    shard_00000/battle_<field>.npy    one row per battle (team sheets, team preview labels, outcome)
    shard_00000/decision_<field>.npy  one row per in-battle decision (state, actions, legal masks)
    ...

Every decision row has `decision_battle`, the index of its battle within the same shard, and
each battle row has `battle_decision_start` / `battle_decision_count` pointing back. All files
are plain .npy so they can be memory-mapped. Unknown values are 0 with a 0/1 `*_known` flag;
categorical values are vocabulary codes (0 = none/padding, 1 = unknown). Items, abilities,
effects, statuses, conditions and moves are stored as codes and joined to their numeric
feature tables at load time (`feature_matrices`).

Side index 0 = the POV player ("self"), 1 = the opponent. Pokemon slots 0-5 follow each
team sheet's order; action / team preview slot numbers are 1-6 (0 = none).
"""

import hashlib
from pathlib import Path

import numpy as np

from embed_state import ACTION_SPACE_SIZE, STATS
from feature_tables import TABLES, load_table
from move_table import build_move_table
from vocab import Vocab, build_vocabs, load_vocabs, save_vocabs

SIDES = ("self", "opponent")
N_SLOTS = 6
N_MOVES = 4
MAX_TYPES = 3  # a Pokemon can gain a third type (Forest's Curse, Trick-or-Treat)
MAX_EFFECTS = 8  # most active volatile effects seen on one Pokemon: 6
BOOST_KEYS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
NATURE_STATS = STATS[1:]
BATTLES_PER_SHARD = 2000

# dtype for every array (leading battle / decision dimension not included in shapes)
SPLITS = ["train", "validation", "test"]  # battle_split codes 0 / 1 / 2


def split_of(set_id: str) -> int:
    """90 / 5 / 5 train / validation / test split by best-of-3 set: every game of a set, and
    both players' sides of each game, land in the same split."""
    bucket = int(hashlib.md5(set_id.encode("utf-8")).hexdigest(), 16) % 100
    return 0 if bucket < 90 else 1 if bucket < 95 else 2


BATTLE_FIELDS: dict[str, tuple[tuple, str]] = {
    "id": ((), "<U64"),
    "pov": ((), "int8"),  # 1 = the record is from p1's side, 2 = from p2's side
    "set_id": ((), "<U96"),
    "format": ((), "int8"),  # Showdown format code (vocab "formats"): which regulation
    "split": ((), "int8"),
    "opp_brought_final": ((N_SLOTS,), "int8"),  # belief labels ('brought' codes), known by game end
    "rating": ((2,), "float32"),
    "rating_known": ((2,), "uint8"),
    "won": ((), "uint8"),
    "ended_by": ((), "int8"),
    "forfeited_by": ((), "int8"),
    "turns": ((), "int16"),
    "decision_start": ((), "int32"),
    "decision_count": ((), "int32"),
    "tp_leads": ((2,), "int8"),
    "tp_leads_known": ((2,), "uint8"),
    "tp_back": ((2,), "int8"),
    "tp_back_known": ((2,), "uint8"),
    "sheet_present": ((2, N_SLOTS), "uint8"),
    "sheet_species": ((2, N_SLOTS), "int16"),
    "sheet_types": ((2, N_SLOTS, 2), "int16"),
    "sheet_base_stats": ((2, N_SLOTS, 6), "int16"),
    "sheet_stat_range": ((2, N_SLOTS, 6, 2), "int16"),
    "sheet_nature": ((2, N_SLOTS), "int16"),
    "sheet_nature_mult": ((2, N_SLOTS, 5), "float32"),
    "sheet_weight": ((2, N_SLOTS), "float32"),
    "sheet_gender": ((2, N_SLOTS), "int8"),
    "sheet_level": ((2, N_SLOTS), "int8"),
    "sheet_ability": ((2, N_SLOTS), "int16"),
    "sheet_item": ((2, N_SLOTS), "int16"),
    "sheet_moves": ((2, N_SLOTS, N_MOVES), "int16"),
    "sheet_mega_present": ((2, N_SLOTS), "uint8"),
    "sheet_mega_species": ((2, N_SLOTS), "int16"),
    "sheet_mega_types": ((2, N_SLOTS, 2), "int16"),
    "sheet_mega_base_stats": ((2, N_SLOTS, 6), "int16"),
    "sheet_mega_stat_range": ((2, N_SLOTS, 6, 2), "int16"),
    "sheet_mega_ability": ((2, N_SLOTS), "int16"),
    "sheet_mega_weight": ((2, N_SLOTS), "float32"),
}

_P = (2, N_SLOTS)  # per side, per team-sheet slot
DECISION_FIELDS: dict[str, tuple[tuple, str]] = {
    "battle": ((), "int32"),
    "turn": ((), "int16"),
    "type": ((), "int8"),
    # field
    "weather": ((), "int16"),
    "weather_turns": ((), "int16"),
    "terrain": ((), "int16"),
    "terrain_turns": ((), "int16"),
    "field_effects": ((MAX_EFFECTS,), "int16"),
    "field_effect_turns": ((MAX_EFFECTS,), "int16"),
    # sides
    "mega_used": ((2,), "uint8"),
    "side_conditions": ((2, MAX_EFFECTS), "int16"),
    "side_condition_turns": ((2, MAX_EFFECTS), "int16"),
    "side_condition_stacks": ((2, MAX_EFFECTS), "int16"),
    # pokemon: knowledge
    "brought": (_P, "int8"),
    "revealed": (_P, "uint8"),
    "position": (_P, "int8"),
    "known": (_P, "uint8"),  # 1 = the battle details below are known to the player
    # pokemon: battle details (0 when not known)
    "species": (_P, "int16"),
    "types": ((*_P, MAX_TYPES), "int16"),
    "base_stats": ((*_P, 6), "int16"),
    "stat_range": ((*_P, 6, 2), "int16"),
    "is_mega": (_P, "uint8"),
    "ability": (_P, "int16"),
    "item": (_P, "int16"),
    "item_lost": (_P, "uint8"),
    "hp_percent": (_P, "int8"),
    "status": (_P, "int8"),
    "status_counter": (_P, "int8"),
    "boosts": ((*_P, 7), "int8"),
    "effects": ((*_P, MAX_EFFECTS), "int16"),
    "effect_counts": ((*_P, MAX_EFFECTS), "int16"),
    "first_turn": (_P, "uint8"),
    "protect_counter": (_P, "int8"),
    "must_recharge": (_P, "uint8"),
    "preparing": (_P, "uint8"),
    "last_move": (_P, "int16"),
    "move_pp": ((*_P, N_MOVES), "int8"),
    "move_pp_known": ((*_P, N_MOVES), "uint8"),
    "move_max_pp": ((*_P, N_MOVES), "int8"),
    "move_last_used": ((*_P, N_MOVES), "uint8"),
    "move_disabled": ((*_P, N_MOVES), "uint8"),
}

# Actions, one per active slot (a, b): `action_*` for the POV player, `opp_action_*` for the
# opponent (labels for the opponent heads; targets are relative to the acting side).
ACTION_FIELDS: dict[str, tuple[tuple, str]] = {
    "kind": ((2,), "int8"),
    "observed_kind": ((2,), "int8"),  # for forced actions: what was seen
    "reason": ((2,), "int8"),
    "index": ((2,), "int8"),
    "index_known": ((2,), "uint8"),
    "move": ((2,), "int16"),
    "move_slot": ((2,), "int8"),
    "move_slot_known": ((2,), "uint8"),
    "target": ((2,), "int8"),
    "target_known": ((2,), "uint8"),
    "mega": ((2,), "uint8"),
    "mega_known": ((2,), "uint8"),
    "switch_to": ((2,), "int8"),
    "illegal_per_mask": ((2,), "uint8"),
    "legal": ((2, ACTION_SPACE_SIZE), "uint8"),
}
for _prefix in ("action", "opp_action"):
    DECISION_FIELDS.update({f"{_prefix}_{name}": spec for name, spec in ACTION_FIELDS.items()})


def _empty(fields: dict[str, tuple[tuple, str]]) -> dict[str, np.ndarray]:
    return {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in fields.items()}


def _known(value, missing=None) -> tuple[int, int]:
    """(value, known flag) for an optional label."""
    return (0, 0) if value is missing or value == "unknown" else (value, 1)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class Encoder:
    def __init__(self, vocabs: dict[str, Vocab]):
        self.v = vocabs

    def _reason(self, reason: str | None) -> int:
        if reason is None:
            return 0
        vocab = self.v["action_reasons"]
        return vocab.code(reason) if reason in vocab else vocab.code("other")

    def _types(self, types: list[str], out: np.ndarray):
        for i, t in enumerate(types[: len(out)]):
            out[i] = self.v["types"].code(t)

    def _stat_range(self, stat_range: dict, out: np.ndarray):
        for i, stat in enumerate(STATS):
            out[i] = stat_range[stat]

    def battle(self, record: dict) -> dict[str, np.ndarray]:
        b = _empty(BATTLE_FIELDS)
        b["id"] = np.array(record["battle_id"], dtype="<U64")
        b["pov"] = int(record["pov"][1])
        b["set_id"] = np.array(record["set_id"], dtype="<U96")
        b["format"] = self.v["formats"].code(record["format"])
        b["split"] = split_of(record["set_id"])
        for slot, status in record["opponent_brought_final"].items():
            b["opp_brought_final"][slot - 1] = self.v["brought"].code(status)
        for i, side in enumerate(SIDES):
            b["rating"][i], b["rating_known"][i] = _known(record["ratings"].get(side))
        outcome = record["outcome"]
        b["won"] = outcome["pov_won"]
        b["ended_by"] = self.v["ended_by"].code(outcome["ended_by"])
        b["forfeited_by"] = self.v["sides"].code(outcome["forfeited_by"])
        b["turns"] = outcome["turns"]
        tp = record["team_preview"]["decision"]
        for i in range(2):
            b["tp_leads"][i], b["tp_leads_known"][i] = _known(tp["leads"][i])
            b["tp_back"][i], b["tp_back_known"][i] = _known(tp["back"][i])

        for s, side in enumerate(SIDES):
            for sheet in record["team_sheets"][side]:
                p = sheet["slot"] - 1
                b["sheet_present"][s, p] = 1
                b["sheet_species"][s, p] = self.v["species"].code(sheet["species"])
                self._types(sheet["types"], b["sheet_types"][s, p])
                b["sheet_base_stats"][s, p] = [sheet["base_stats"][k] for k in STATS]
                self._stat_range(sheet["stat_range"], b["sheet_stat_range"][s, p])
                b["sheet_nature"][s, p] = self.v["natures"].code(sheet["nature"])
                b["sheet_nature_mult"][s, p] = [sheet["nature_multipliers"][k] for k in NATURE_STATS]
                b["sheet_weight"][s, p] = sheet["weight_kg"] or 0
                b["sheet_gender"][s, p] = self.v["genders"].code(sheet["gender"])
                b["sheet_level"][s, p] = sheet["level"]
                b["sheet_ability"][s, p] = self.v["abilities"].code(sheet["ability"])
                b["sheet_item"][s, p] = self.v["items"].code(sheet["item"])
                for m, move in enumerate(sheet["moves"][:N_MOVES]):
                    b["sheet_moves"][s, p, m] = self.v["moves"].code(move["id"])
                mega = sheet["mega"]
                if mega:
                    b["sheet_mega_present"][s, p] = 1
                    b["sheet_mega_species"][s, p] = self.v["species"].code(mega["species"])
                    self._types(mega["types"], b["sheet_mega_types"][s, p])
                    b["sheet_mega_base_stats"][s, p] = [mega["base_stats"][k] for k in STATS]
                    self._stat_range(mega["stat_range"], b["sheet_mega_stat_range"][s, p])
                    b["sheet_mega_ability"][s, p] = self.v["abilities"].code(mega["ability"])
                    b["sheet_mega_weight"][s, p] = mega["weight_kg"] or 0
        return b

    def decision(self, decision: dict, battle_index: int) -> dict[str, np.ndarray]:
        d = _empty(DECISION_FIELDS)
        state = decision["state"]
        d["battle"] = battle_index
        d["turn"] = state["turn"]
        d["type"] = self.v["decision_types"].code(state["decision_type"])

        field = state["field"]
        if field["weather"]:
            d["weather"] = self.v["weathers"].code(field["weather"]["id"])
            d["weather_turns"] = field["weather"]["turns_active"]
        if field["terrain"]:
            d["terrain"] = self.v["terrains"].code(field["terrain"]["id"])
            d["terrain_turns"] = field["terrain"]["turns_active"]
        for i, effect in enumerate(field["field_effects"][:MAX_EFFECTS]):
            d["field_effects"][i] = self.v["field_effects"].code(effect["id"])
            d["field_effect_turns"][i] = effect["turns_active"]

        for s, side in enumerate(SIDES):
            side_state = state[side]
            d["mega_used"][s] = side_state["mega_used"]
            for i, cond in enumerate(side_state["conditions"][:MAX_EFFECTS]):
                d["side_conditions"][s, i] = self.v["side_conditions"].code(cond["id"])
                d["side_condition_turns"][s, i] = cond.get("turns_active", 0)
                d["side_condition_stacks"][s, i] = cond.get("stacks", 0)
            for mon in side_state["pokemon"]:
                self._pokemon(d, s, mon)

        self._actions(d, "action", decision["actions"])
        self._actions(d, "opp_action", decision["opponent_actions"])
        return d

    def _actions(self, d: dict, prefix: str, actions: list[dict]):
        for a, action in enumerate(actions):
            d[f"{prefix}_kind"][a] = self.v["action_kinds"].code(action["kind"])
            if "observed_kind" in action:
                d[f"{prefix}_observed_kind"][a] = self.v["action_kinds"].code(action["observed_kind"])
            d[f"{prefix}_reason"][a] = self._reason(action.get("reason"))
            d[f"{prefix}_index"][a], d[f"{prefix}_index_known"][a] = _known(action.get("index"))
            if action.get("move"):
                d[f"{prefix}_move"][a] = self.v["moves"].code(action["move"])
            d[f"{prefix}_move_slot"][a], d[f"{prefix}_move_slot_known"][a] = _known(action.get("move_slot"))
            d[f"{prefix}_target"][a], d[f"{prefix}_target_known"][a] = _known(action.get("target"))
            d[f"{prefix}_mega"][a], d[f"{prefix}_mega_known"][a] = _known(action.get("mega"))
            d[f"{prefix}_switch_to"][a] = action.get("switch_to") or 0
            d[f"{prefix}_illegal_per_mask"][a] = action["illegal_per_mask"]
            d[f"{prefix}_legal"][a] = action["legal"]

    def _pokemon(self, d: dict, s: int, mon: dict):
        p = mon["slot"] - 1
        d["brought"][s, p] = self.v["brought"].code(mon["brought"])
        d["revealed"][s, p] = mon["revealed"]
        d["position"][s, p] = self.v["positions"].code(mon["position"])
        dyn = mon["dynamic"]
        if dyn is None:
            return
        d["known"][s, p] = 1
        form = dyn["form"]
        d["species"][s, p] = self.v["species"].code(form["species"])
        self._types(form["types"], d["types"][s, p])
        d["base_stats"][s, p] = [form["base_stats"][k] for k in STATS]
        self._stat_range(form["stat_range"], d["stat_range"][s, p])
        d["is_mega"][s, p] = dyn["is_mega"]
        d["ability"][s, p] = self.v["abilities"].code(dyn["ability"])
        d["item"][s, p] = self.v["items"].code(dyn["item"])
        d["item_lost"][s, p] = dyn["item_lost"]
        d["hp_percent"][s, p] = dyn["hp_percent"]
        d["status"][s, p] = self.v["statuses"].code(dyn["status"])
        d["status_counter"][s, p] = dyn["status_counter"]
        d["boosts"][s, p] = [dyn["boosts"][k] for k in BOOST_KEYS]
        for i, effect in enumerate(dyn["effects"][:MAX_EFFECTS]):
            d["effects"][s, p, i] = self.v["effects"].code(effect["id"])
            d["effect_counts"][s, p, i] = effect["count"]
        d["first_turn"][s, p] = dyn["first_turn"]
        d["protect_counter"][s, p] = dyn["protect_counter"]
        d["must_recharge"][s, p] = dyn["must_recharge"]
        d["preparing"][s, p] = dyn["preparing"]
        d["last_move"][s, p] = self.v["moves"].code(dyn["last_move"])
        for m, move in enumerate(dyn["moves"][:N_MOVES]):
            d["move_pp"][s, p, m], d["move_pp_known"][s, p, m] = _known(move["pp"])
            d["move_max_pp"][s, p, m] = move["max_pp"] or 0
            d["move_last_used"][s, p, m] = move["is_last_used"]
            d["move_disabled"][s, p, m] = move["is_disabled"]


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


class ShardWriter:
    """Collects encoded battles and writes a shard directory every `battles_per_shard` battles."""

    def __init__(self, root: Path, battles_per_shard: int = BATTLES_PER_SHARD):
        self.root = root
        self.battles_per_shard = battles_per_shard
        self.vocabs = build_vocabs()
        self.encoder = Encoder(self.vocabs)
        self.shard_index = 0
        self._battles: list[dict] = []
        self._decisions: list[dict] = []
        root.mkdir(parents=True, exist_ok=True)
        if any(root.glob("shard_*")):
            raise FileExistsError(f"{root} already has shards; write to an empty directory")
        save_vocabs(self.vocabs, root / "vocab")

    def add(self, record: dict):
        battle = self.encoder.battle(record)
        battle["decision_start"] = len(self._decisions)
        battle["decision_count"] = len(record["decisions"])
        battle_index = len(self._battles)
        # Encode everything first so a failing record never leaves a half-added battle
        decisions = [self.encoder.decision(dec, battle_index) for dec in record["decisions"]]
        self._battles.append(battle)
        self._decisions.extend(decisions)
        if len(self._battles) >= self.battles_per_shard:
            self.flush()

    def flush(self):
        if not self._battles:
            return
        directory = self.root / f"shard_{self.shard_index:05d}"
        directory.mkdir()
        for prefix, rows, fields in (("battle", self._battles, BATTLE_FIELDS), ("decision", self._decisions, DECISION_FIELDS)):
            for name, (shape, dtype) in fields.items():
                stacked = np.stack([row[name] for row in rows]) if rows else np.zeros((0, *shape), dtype=dtype)
                np.save(directory / f"{prefix}_{name}.npy", stacked.astype(dtype, copy=False))
        self.shard_index += 1
        self._battles, self._decisions = [], []

    def close(self):
        self.flush()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def shard_paths(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("shard_*") if p.is_dir())


def load_shard(directory: Path, mmap: bool = True) -> dict[str, np.ndarray]:
    """All arrays of one shard, keyed 'battle_<field>' / 'decision_<field>' (memory-mapped by default)."""
    mode = "r" if mmap else None
    return {path.stem: np.load(path, mmap_mode=mode) for path in sorted(directory.glob("*.npy"))}


def feature_matrices(vocabs: dict[str, Vocab]) -> dict[str, tuple[list[str], np.ndarray]]:
    """Numeric feature tables aligned to vocabulary codes: matrix[code] is the feature row
    for that ID. IDs with no table row (and the reserved codes) get the column defaults,
    plus a final 'has_row' column (1 = the ID has a curated row)."""
    table_for_vocab = {
        "items": "items",
        "abilities": "abilities",
        "effects": "effects",
        "statuses": "effects",
        "side_conditions": "conditions",
        "field_effects": "conditions",
        "terrains": "conditions",
        "weathers": "conditions",
    }
    matrices = {}
    for vocab_name, table_name in table_for_vocab.items():
        columns, rows = load_table(table_name)
        defaults = [float(v) for v in TABLES[table_name][1].values()]
        vocab = vocabs[vocab_name]
        matrix = np.tile(np.array(defaults + [0.0], dtype=np.float32), (len(vocab), 1))
        for code, name in enumerate(vocab.names):
            key = "null" if (vocab_name == "items" and code == 0) else name
            if key in rows:
                matrix[code] = rows[key] + [1.0]
        matrices[vocab_name] = (columns + ["has_row"], matrix)
    matrices["moves"] = build_move_table(vocabs["moves"])
    return matrices


def load_dataset_vocabs(root: Path) -> dict[str, Vocab]:
    return load_vocabs(root / "vocab")


# ---------------------------------------------------------------------------
# Normalization stats (decision 9: per-column mean / std from the training split)
# ---------------------------------------------------------------------------

# Continuous arrays: name -> (array whose nonzero entries mark valid values, or None for every
# row; number of trailing feature dimensions that get their own mean / std). Values are pooled
# over battles / decisions, sides, Pokemon and moves. Codes and 0/1 flags are not normalized.
STAT_FIELDS: dict[str, tuple[str | None, int]] = {
    "battle_rating": ("battle_rating_known", 0),
    "battle_sheet_base_stats": ("battle_sheet_present", 1),
    "battle_sheet_stat_range": ("battle_sheet_present", 2),
    "battle_sheet_nature_mult": ("battle_sheet_present", 1),
    "battle_sheet_weight": ("battle_sheet_present", 0),
    "battle_sheet_level": ("battle_sheet_present", 0),
    "battle_sheet_mega_base_stats": ("battle_sheet_mega_present", 1),
    "battle_sheet_mega_stat_range": ("battle_sheet_mega_present", 2),
    "battle_sheet_mega_weight": ("battle_sheet_mega_present", 0),
    "decision_turn": (None, 0),
    "decision_weather_turns": ("decision_weather", 0),
    "decision_terrain_turns": ("decision_terrain", 0),
    "decision_field_effect_turns": ("decision_field_effects", 0),
    "decision_side_condition_turns": ("decision_side_conditions", 0),
    "decision_side_condition_stacks": ("decision_side_conditions", 0),
    "decision_base_stats": ("decision_known", 1),
    "decision_stat_range": ("decision_known", 2),
    "decision_hp_percent": ("decision_known", 0),
    "decision_status_counter": ("decision_known", 0),
    "decision_boosts": ("decision_known", 1),
    "decision_effect_counts": ("decision_effects", 0),
    "decision_protect_counter": ("decision_known", 0),
    "decision_move_pp": ("decision_move_pp_known", 0),
    "decision_move_max_pp": ("decision_move_pp_known", 0),
}

# Feature-table vocabularies -> (code array, mask array or None) whose occurrences in the
# training split weight the table's column stats
TABLE_OCCURRENCES: dict[str, list[tuple[str, str | None]]] = {
    "moves": [("battle_sheet_moves", None)],
    "items": [("battle_sheet_item", "battle_sheet_present"), ("decision_item", "decision_known")],
    "abilities": [
        ("battle_sheet_ability", "battle_sheet_present"),
        ("battle_sheet_mega_ability", "battle_sheet_mega_present"),
        ("decision_ability", "decision_known"),
    ],
    "effects": [("decision_effects", None)],
    "statuses": [("decision_status", None)],
    "side_conditions": [("decision_side_conditions", None)],
    "field_effects": [("decision_field_effects", None)],
    "terrains": [("decision_terrain", None)],
    "weathers": [("decision_weather", None)],
}


def _train_rows(shard: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    battle_train = np.asarray(shard["battle_split"]) == 0
    decision_train = battle_train[np.asarray(shard["decision_battle"])]
    return battle_train, decision_train


def compute_stats(root: Path):
    """Computes mean / std over the training split and saves them to <root>/stats/:
    <array>.mean.npy / <array>.std.npy for STAT_FIELDS, and table_<vocab>.mean.npy / .std.npy
    for the feature matrices (weighted by how often each ID occurs). Binary (0/1) table
    columns get mean 0 / std 1 so flags stay 0/1. std is never below 1e-6 (set to 1)."""
    sums: dict[str, list[np.ndarray]] = {}
    counts: dict[str, np.ndarray] = {}
    vocabs = load_dataset_vocabs(root)
    code_counts = {name: np.zeros(len(vocabs[name]), dtype=np.float64) for name in TABLE_OCCURRENCES}

    for path in shard_paths(root):
        shard = load_shard(path)
        rows = dict(zip(("battle", "decision"), _train_rows(shard)))
        for name, (mask_name, feature_dims) in STAT_FIELDS.items():
            values = np.asarray(shard[name], dtype=np.float64)[rows[name.split("_")[0]]]
            lead_shape = values.shape[: values.ndim - feature_dims]
            if mask_name is None:
                valid = np.ones(lead_shape, dtype=bool)
            else:
                valid = np.asarray(shard[mask_name])[rows[mask_name.split("_")[0]]] != 0
            flat = values.reshape(-1, *values.shape[values.ndim - feature_dims :])[valid.reshape(-1)]
            total, total_sq = flat.sum(axis=0), (flat**2).sum(axis=0)
            if name in sums:
                sums[name][0] += total
                sums[name][1] += total_sq
                counts[name] += len(flat)
            else:
                sums[name] = [total, total_sq]
                counts[name] = np.array(len(flat), dtype=np.float64)
        for vocab_name, sources in TABLE_OCCURRENCES.items():
            for code_name, mask_name in sources:
                codes = np.asarray(shard[code_name])[rows[code_name.split("_")[0]]]
                if mask_name is not None:
                    mask = np.asarray(shard[mask_name])[rows[mask_name.split("_")[0]]] != 0
                    codes = codes.reshape(*mask.shape, -1)[mask].reshape(-1)
                code_counts[vocab_name] += np.bincount(codes.reshape(-1), minlength=len(vocabs[vocab_name]))

    out = root / "stats"
    out.mkdir(exist_ok=True)
    for name, (total, total_sq) in sums.items():
        n = max(float(counts[name]), 1.0)
        mean = total / n
        std = np.sqrt(np.maximum(total_sq / n - mean**2, 0))
        std = np.where(std < 1e-6, 1.0, std)
        np.save(out / f"{name}.mean.npy", mean.astype(np.float32))
        np.save(out / f"{name}.std.npy", std.astype(np.float32))

    matrices = feature_matrices(vocabs)
    for vocab_name, weights in code_counts.items():
        weights[0] = 0 if vocab_name != "items" else weights[0]  # code 0 is padding except "no item"
        matrix = matrices[vocab_name][1].astype(np.float64)
        w = weights / max(weights.sum(), 1.0)
        mean = (w[:, None] * matrix).sum(axis=0)
        std = np.sqrt(np.maximum((w[:, None] * matrix**2).sum(axis=0) - mean**2, 0))
        binary = np.all((matrix == 0) | (matrix == 1), axis=0)
        mean = np.where(binary, 0.0, mean)
        std = np.where(binary | (std < 1e-6), 1.0, std)
        np.save(out / f"table_{vocab_name}.mean.npy", mean.astype(np.float32))
        np.save(out / f"table_{vocab_name}.std.npy", std.astype(np.float32))


def load_stats(root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{name: (mean, std)}; normalize with (value - mean) / std."""
    stats = {}
    for path in sorted((root / "stats").glob("*.mean.npy")):
        name = path.name[: -len(".mean.npy")]
        stats[name] = (np.load(path), np.load(path.with_name(f"{name}.std.npy")))
    return stats
