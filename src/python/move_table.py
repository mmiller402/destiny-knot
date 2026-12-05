"""
Global numeric move table: every data field of Showdown's move entry (with Pokemon
Champions changes applied) flattened into numeric columns, one row per move code in
the 'moves' vocabulary. Battle records store move codes; the training loader joins
this table by code.

Columns are generated from the full Gen 9 move data (not from replays), so they are
stable: one-hot groups list every value that any move uses (flags, targets, volatile
statuses, side conditions, ...). Behaviour only expressed as code is not in the table
beyond the power_varies / type_varies flags.
"""

import numpy as np

from embed_state import champions_max_pp, champions_move_entry
from feature_tables import BOOST_STATS, MAJOR_STATUSES, TYPES
from vocab import RESERVED, Vocab

CATEGORIES = ["Physical", "Special", "Status"]

# Simple true/false data fields -> column name
BOOL_FIELDS = {
    "breaksProtect": "breaks_protect",
    "stallingMove": "stalling_move",
    "willCrit": "will_crit",
    "ignoreDefensive": "ignore_defensive",
    "ignoreEvasion": "ignore_evasion",
    "thawsTarget": "thaws_target",
    "hasCrashDamage": "crash_damage",
    "sleepUsable": "sleep_usable",
    "smartTarget": "smart_target",
    "tracksTarget": "tracks_target",
    "mindBlownRecoil": "mind_blown_recoil",
    "stealsBoosts": "steals_boosts",
    "hasSheerForceBoost": "sheer_force_boost",
}


def _fraction(value) -> float:
    """Showdown stores drain/recoil/heal as [numerator, denominator]."""
    if isinstance(value, list):
        return value[0] / value[1]
    return float(value or 0)


def _secondaries(entry: dict) -> list[dict]:
    if entry.get("secondaries"):
        return entry["secondaries"]
    return [entry["secondary"]] if entry.get("secondary") else []


def _collect_values(entries: dict[str, dict]) -> dict[str, list[str]]:
    values: dict[str, set] = {k: set() for k in ("flags", "targets", "volatiles", "side", "pseudo", "weather", "terrain", "slot")}
    for e in entries.values():
        values["flags"] |= set(e.get("flags", {}))
        values["targets"].add(e["target"])
        for vs in [e.get("volatileStatus"), (e.get("self") or {}).get("volatileStatus")]:
            if vs:
                values["volatiles"].add(vs)
        for sec in _secondaries(e):
            if sec.get("volatileStatus"):
                values["volatiles"].add(sec["volatileStatus"])
        for field, key in (("sideCondition", "side"), ("pseudoWeather", "pseudo"), ("weather", "weather"),
                           ("terrain", "terrain"), ("slotCondition", "slot")):  # fmt: skip
            if e.get(field):
                values[key].add(e[field])
    return {k: sorted(v) for k, v in values.items()}


def build_move_table(moves_vocab: Vocab) -> tuple[list[str], np.ndarray]:
    """Returns (column names, float32 matrix [len(vocab), n_columns]). Reserved codes
    (none / unknown) are all-zero rows."""
    move_ids = moves_vocab.names[len(RESERVED) :]
    entries = {m: champions_move_entry(m) for m in move_ids}
    values = _collect_values(entries)

    columns = [
        "base_power", "accuracy", "always_hits", "pp", "max_pp", "priority", "crit_ratio",
        *[f"category_{c.lower()}" for c in CATEGORIES],
        *[f"type_{t}" for t in TYPES], "type_other",
        *[f"target_{t}" for t in values["targets"]],
        *[f"flag_{f}" for f in values["flags"]],
        "secondary_chance",
        *[f"secondary_status_{s}" for s in MAJOR_STATUSES],
        *[f"secondary_volatile_{v}" for v in values["volatiles"]],
        *[f"secondary_target_boost_{s}" for s in BOOST_STATS],
        *[f"secondary_self_boost_{s}" for s in BOOST_STATS],
        *[f"self_boost_{s}" for s in BOOST_STATS],
        *[f"target_boost_{s}" for s in BOOST_STATS],
        *[f"status_{s}" for s in MAJOR_STATUSES],
        *[f"volatile_{v}" for v in values["volatiles"]],
        *[f"self_volatile_{v}" for v in values["volatiles"]],
        *[f"side_condition_{v}" for v in values["side"]],
        *[f"pseudo_weather_{v}" for v in values["pseudo"]],
        *[f"weather_{v}" for v in values["weather"]],
        *[f"terrain_{v}" for v in values["terrain"]],
        *[f"slot_condition_{v}" for v in values["slot"]],
        "drain", "recoil", "heal", "multihit_min", "multihit_max", "multiaccuracy",
        "self_switch", "force_switch", "selfdestruct", "ohko", "ignore_immunity", "non_ghost_target",
        "calls_move", "fixed_damage", "uses_own_defense", "targets_defense", "uses_target_attack",
        "condition_duration", "power_varies", "type_varies", "is_nonstandard",
        *BOOL_FIELDS.values(),
    ]  # fmt: skip
    index = {c: i for i, c in enumerate(columns)}
    table = np.zeros((len(moves_vocab), len(columns)), dtype=np.float32)

    for move_id, e in entries.items():
        row = table[moves_vocab.code(move_id)]

        def put(column, value=1.0):
            row[index[column]] = value

        put("base_power", e.get("basePower", 0))
        if e.get("accuracy") is True:
            put("always_hits")
            put("accuracy", 100)
        else:
            put("accuracy", e.get("accuracy", 0))
        put("pp", e["pp"])
        put("max_pp", champions_max_pp(e))
        put("priority", e.get("priority", 0))
        put("crit_ratio", e.get("critRatio", 1))
        put(f"category_{e['category'].lower()}")
        move_type = e["type"].lower()
        put(f"type_{move_type}" if move_type in TYPES else "type_other")
        put(f"target_{e['target']}")
        for flag in e.get("flags", {}):
            put(f"flag_{flag}")

        for sec in _secondaries(e):
            chance = sec.get("chance", 100) / 100
            row[index["secondary_chance"]] = max(row[index["secondary_chance"]], chance)
            if sec.get("status") in MAJOR_STATUSES:
                put(f"secondary_status_{sec['status']}", chance)
            if sec.get("volatileStatus"):
                put(f"secondary_volatile_{sec['volatileStatus']}", chance)
            for stat, stages in (sec.get("boosts") or {}).items():
                put(f"secondary_target_boost_{stat}", stages)
            for stat, stages in ((sec.get("self") or {}).get("boosts") or {}).items():
                put(f"secondary_self_boost_{stat}", stages)

        for stat, stages in ((e.get("self") or {}).get("boosts") or (e.get("selfBoost") or {}).get("boosts") or {}).items():
            put(f"self_boost_{stat}", stages)
        for stat, stages in (e.get("boosts") or {}).items():
            put(f"target_boost_{stat}", stages)
        if e.get("status") in MAJOR_STATUSES:
            put(f"status_{e['status']}")
        if e.get("volatileStatus"):
            put(f"volatile_{e['volatileStatus']}")
        if (e.get("self") or {}).get("volatileStatus"):
            put(f"self_volatile_{e['self']['volatileStatus']}")
        for field, prefix in (("sideCondition", "side_condition"), ("pseudoWeather", "pseudo_weather"),
                              ("weather", "weather"), ("terrain", "terrain"), ("slotCondition", "slot_condition")):  # fmt: skip
            if e.get(field):
                put(f"{prefix}_{e[field]}")

        put("drain", _fraction(e.get("drain")))
        put("recoil", _fraction(e.get("recoil")))
        put("heal", _fraction(e.get("heal")))
        multihit = e.get("multihit")
        if multihit:
            low, high = (multihit, multihit) if isinstance(multihit, int) else multihit
            put("multihit_min", low)
            put("multihit_max", high)
        put("multiaccuracy", float(bool(e.get("multiaccuracy"))))
        put("self_switch", float(bool(e.get("selfSwitch"))))
        put("force_switch", float(bool(e.get("forceSwitch"))))
        put("selfdestruct", float(bool(e.get("selfdestruct"))))
        put("ohko", float(bool(e.get("ohko"))))
        put("ignore_immunity", float(bool(e.get("ignoreImmunity"))))
        put("non_ghost_target", float(bool(e.get("nonGhostTarget"))))
        put("calls_move", float(bool(e.get("callsMove"))))
        put("fixed_damage", float(bool(e.get("damage"))))
        put("uses_own_defense", float(e.get("overrideOffensiveStat") == "def"))
        put("targets_defense", float(e.get("overrideDefensiveStat") == "def"))
        put("uses_target_attack", float(e.get("overrideOffensivePokemon") == "target"))
        put("condition_duration", (e.get("condition") or {}).get("duration", 0))
        put("power_varies", float(any(k in e for k in ("basePowerCallback", "onBasePower"))))
        put("type_varies", float("onModifyType" in e))
        put("is_nonstandard", float(bool(e.get("isNonstandard"))))
        for field, column in BOOL_FIELDS.items():
            put(column, float(bool(e.get(field))))
    return columns, table
