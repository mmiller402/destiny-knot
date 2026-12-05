"""
Numeric feature tables for items, abilities, volatile effects/statuses and field/side
conditions (see FEATURE_TABLES.md).

Every column is numeric and has a default (multipliers 1.0, flags/amounts 0). The curated
JSON files in game_data/ store only the non-default values for each ID; `load_table`
expands them into full rows with a fixed column order, ready to be joined onto battle
records at training time by ID.

Values come from Pokemon Showdown's simulator data (data/*.ts and data/mods/champions/*.ts),
which is what the replays were played on; Bulbapedia was used where Showdown's code is unclear.
"""

import json
from pathlib import Path

GAME_DATA_PATH = Path(__file__).resolve().parent / "game_data"

TYPES = [
    "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground",
    "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy",
]  # fmt: skip
STATS = ["atk", "def", "spa", "spd", "spe"]
BOOST_STATS = STATS + ["accuracy", "evasion"]
WEATHERS = ["sun", "rain", "sand", "snow"]
TERRAINS = ["electric", "grassy", "psychic", "misty"]
MAJOR_STATUSES = ["brn", "par", "psn", "tox", "slp", "frz"]
MOVE_FLAGS = ["contact", "punch", "bite", "slicing", "pulse", "sound", "wind", "powder"]


def _cols(prefix: str, names: list[str], default: float) -> dict[str, float]:
    return {f"{prefix}{name}": default for name in names}


ITEM_COLUMNS: dict[str, float] = {
    # Category (one-hot; all zero = other)
    **_cols("category_", [
        "mega_stone", "choice", "type_boost", "resist_berry", "heal_berry", "status_berry",
        "stat_berry", "herb", "survival", "passive_heal", "damage_boost", "switch_trigger",
        "status_orb", "utility",
    ], 0),  # fmt: skip
    "consumable": 0,
    # Always-on stat multipliers (Choice Scarf spe 1.5, Assault Vest spd 1.5)
    **_cols("stat_mult_", BOOST_STATS, 1.0),
    "locks_move": 0,
    "blocks_status_moves": 0,
    # Damage dealt
    **_cols("attack_mult_", TYPES, 1.0),  # Charcoal: fire 1.2
    "damage_mult": 1.0,  # Life Orb 1.3
    "super_effective_damage_mult": 1.0,  # Expert Belt 1.2
    "recoil_per_hit_fraction": 0,  # Life Orb 0.1
    "crit_stage_bonus": 0,  # Scope Lens 1
    # Damage taken
    **_cols("resist_berry_mult_", TYPES, 1.0),  # Chople: fighting 0.5 (super-effective hits, once)
    **_cols("defense_mult_", TYPES, 1.0),  # Air Balloon: ground 0 (until hit)
    "contact_damage_fraction": 0,  # Rocky Helmet 1/6 of attacker's max HP
    # Healing / curing
    "heal_fraction": 0,  # Sitrus 0.25
    "heal_trigger_hp_fraction": 0,  # Sitrus 0.5
    "heal_per_turn_fraction": 0,  # Leftovers 1/16
    "cures_major_status": 0,  # Lum Berry
    **_cols("cures_status_", MAJOR_STATUSES, 0),  # single-status berries
    "cures_move_restrictions": 0,  # Mental Herb (Taunt, Encore, Disable, ...)
    "restores_lowered_stats": 0,  # White Herb
    "survives_hit_from_full_hp": 0,  # Focus Sash
    # Switching
    "switch_out_when_hit": 0,  # Eject Button
    "switch_out_on_stat_drop": 0,  # Eject Pack
    "forces_attacker_switch_on_hit": 0,  # Red Card
    "move_first_chance": 0,  # Quick Claw 0.2
    # Durations
    "weather_turns_bonus": 0,  # Damp Rock etc. +3
    "terrain_turns_bonus": 0,  # Terrain Extender +3
    "screen_turns_bonus": 0,  # Light Clay +3
    # Triggered stat boosts (stages) and what triggers them
    **_cols("trigger_boost_", BOOST_STATS, 0),
    "trigger_hp_fraction": 0,  # pinch berries 0.25
    "trigger_super_effective_hit": 0,  # Weakness Policy
    "trigger_intimidated": 0,  # Adrenaline Orb
    "trigger_hit_physical": 0,  # Kee Berry
    "trigger_hit_special": 0,  # Maranga Berry
    **_cols("trigger_hit_by_type_", TYPES, 0),  # Absorb Bulb: water
    # Other effects
    **_cols("inflicts_self_status_", ["brn", "tox"], 0),  # Flame Orb / Toxic Orb
    "blocks_powder_and_weather_damage": 0,  # Safety Goggles
    "ignores_contact_effects": 0,  # Protective Pads
    "ignores_hazards": 0,  # Heavy-Duty Boots
    "protects_ability": 0,  # Ability Shield
    "heal_on_damage_dealt_fraction": 0,  # Shell Bell 1/8 of damage dealt
    "flinch_chance_on_hit": 0,  # King's Rock 0.1
    "foe_accuracy_mult": 1.0,  # Bright Powder 3686/4096
    "survive_ko_chance": 0,  # Focus Band 0.1
    "cures_confusion": 0,  # Persim Berry, Lum Berry
    "heal_flat_hp": 0,  # Oran Berry 10 HP
    "restores_pp": 0,  # Leppa Berry 10 PP
}

ABILITY_COLUMNS: dict[str, float] = {
    # Always-on stat multipliers (Huge Power atk 2.0, Fur Coat def 2.0)
    **_cols("stat_mult_", BOOST_STATS, 1.0),
    # Weather / terrain dependent multipliers
    **{f"{stat}_mult_in_{w}": 1.0 for w in WEATHERS for stat in ("atk", "def", "spa", "spe")},
    **{f"spe_mult_on_{t}_terrain": 1.0 for t in TERRAINS},
    # Conditional multipliers
    "atk_mult_when_statused": 1.0,  # Guts 1.5
    "def_mult_when_statused": 1.0,  # Marvel Scale 1.5
    "spe_mult_when_statused": 1.0,  # Quick Feet 1.5
    "acts_as_in_sun": 0,  # Mega Sol (Champions)
    "negates_weather": 0,  # Cloud Nine
    "locks_move": 0,  # Gorilla Tactics
    "spe_mult_after_item_lost": 1.0,  # Unburden 2.0
    "spe_boost_each_turn": 0,  # Speed Boost +1
    # Switch-in effects
    **_cols("on_entry_foe_boost_", BOOST_STATS, 0),  # Intimidate: atk -1
    **_cols("on_entry_sets_weather_", WEATHERS, 0),
    **_cols("on_entry_sets_terrain_", TERRAINS, 0),
    "on_entry_heals_ally_fraction": 0,  # Hospitality 0.25
    # Type interactions
    **_cols("defense_mult_", TYPES, 1.0),  # Levitate ground 0, Thick Fat fire/ice 0.5
    **_cols("absorbs_type_", TYPES, 0),  # Water Absorb water 1 (immune + effect below)
    "absorb_heal_fraction": 0,  # Water Absorb 0.25
    **_cols("absorb_boost_", BOOST_STATS, 0),  # Lightning Rod spa +1
    "redirects_absorbed_type": 0,  # Lightning Rod / Storm Drain
    **_cols("attack_mult_", TYPES, 1.0),  # Transistor electric 1.3
    **_cols("low_hp_attack_mult_", TYPES, 1.0),  # Blaze fire 1.5 at <= 1/3 HP
    **_cols("normal_moves_become_", TYPES, 0),  # Pixilate: fairy
    "converted_move_power_mult": 1.0,  # Pixilate 1.2
    "stab_mult": 1.5,  # Adaptability 2.0
    # Move-property power multipliers
    **_cols("flag_power_mult_", MOVE_FLAGS, 1.0),  # Tough Claws contact 1.3, Sharpness slicing 1.5
    "low_power_move_mult": 1.0,  # Technician 1.5 (base power <= 60)
    "secondary_effect_move_mult": 1.0,  # Sheer Force 1.3
    "recoil_move_mult": 1.0,  # Reckless 1.2
    "super_effective_damage_mult": 1.0,  # Neuroforce 1.25
    "crit_stage_bonus": 0,  # Super Luck 1
    "crit_damage_mult": 1.0,  # Sniper 1.5
    # Damage taken
    "damage_taken_mult_full_hp": 1.0,  # Multiscale 0.5
    "super_effective_taken_mult": 1.0,  # Filter / Solid Rock 0.75
    "contact_taken_mult": 1.0,  # Fluffy 0.5
    "special_taken_mult": 1.0,  # Ice Scales 0.5
    "ally_damage_taken_mult": 1.0,  # Friend Guard 0.75
    # Priority
    "priority_bonus_status_moves": 0,  # Prankster +1
    "priority_bonus_flying_full_hp": 0,  # Gale Wings +1
    "priority_bonus_healing_moves": 0,  # Triage +3
    "blocks_foe_priority": 0,  # Armor Tail, Queenly Majesty, Dazzling
    # Immunities
    **_cols("immune_status_", MAJOR_STATUSES, 0),
    "immune_flinch": 0,  # Inner Focus
    "immune_intimidate": 0,  # Inner Focus, Oblivious, Own Tempo, Scrappy
    "immune_confusion": 0,  # Own Tempo
    "immune_stat_drops": 0,  # Clear Body
    "reflects_stat_drops": 0,  # Mirror Armor
    "immune_sound": 0,  # Soundproof
    "immune_powder": 0,  # Overcoat
    "immune_weather_damage": 0,  # Overcoat, Sand Veil, ...
    "immune_indirect_damage": 0,  # Magic Guard
    # Reactions
    **_cols("on_stat_drop_boost_", BOOST_STATS, 0),  # Defiant atk +2, Competitive spa +2
    **_cols("on_hit_boost_", BOOST_STATS, 0),  # Stamina def +1
    **_cols("on_ko_boost_", BOOST_STATS, 0),  # Moxie atk +1
    "contact_damage_fraction": 0,  # Rough Skin 1/8
    **_cols("contact_status_chance_", MAJOR_STATUSES, 0),  # Static par 0.3
    "disable_on_hit_chance": 0,  # Cursed Body 0.3
    "heal_on_switch_out_fraction": 0,  # Regenerator 1/3
    "cures_status_on_switch_out": 0,  # Natural Cure
    "blocks_foe_berries": 0,  # Unnerve
    "ignores_foe_abilities": 0,  # Mold Breaker
    "accuracy_mult": 1.0,  # Compound Eyes 1.3, Hustle 3277/4096 (physical)
    "never_misses": 0,  # No Guard
    "immune_crits": 0,  # Shell Armor
    "no_recoil_damage": 0,  # Rock Head
    "survives_hit_from_full_hp": 0,  # Sturdy
    "move_first_chance": 0,  # Quick Draw 0.3 (damaging moves)
    "reflects_status_moves": 0,  # Magic Bounce
    "ignores_foe_boosts": 0,  # Unaware
    "inverts_stat_changes": 0,  # Contrary
    "doubles_stat_changes": 0,  # Simple
    "changes_own_type": 0,  # Protean, Mimicry
    "on_damaged_burns_attacker": 0,  # Spicy Spray (Champions)
    "contact_move_poison_chance": 0,  # Poison Touch 0.3
    "bypasses_protect_contact": 0,  # Unseen Fist (Champions: contact moves)
    "traps_foes": 0,  # Shadow Tag, Arena Trap
    "copies_or_changes_form": 0,  # Stance Change, Zero to Hero, Disguise, ...
}

EFFECT_COLUMNS: dict[str, float] = {
    # Covers volatile effects (poke-env Effect) and major statuses
    "is_major_status": 0,
    "blocks_switching": 0,
    "blocks_status_moves": 0,
    "locks_move": 0,
    "disables_a_move": 0,
    **_cols("blocks_move_flag_", ["sound", "heal"], 0),
    "hp_change_per_turn": 0,  # Leech Seed -1/8 (negative = damage)
    "max_duration_turns": 0,  # 0 = until removed
    "chance_to_not_act": 0,  # Paralysis 1/8 in Champions
    "faints_when_counter_ends": 0,  # Perish Song
    "protects": 0,
    "redirects_moves": 0,  # Follow Me, Rage Powder
    "damage_dealt_mult": 1.0,  # Helping Hand 1.5
    **_cols("stat_mult_", BOOST_STATS, 1.0),  # Burn atk 0.5, Paralysis spe 0.5
    "stockpile_level": 0,
    "perish_counter": 0,
    "takes_extra_damage": 0,  # Tar Shot, Minimize, ...
    "type_changed": 0,
    "copies_or_changes_ability": 0,
    "substitute": 0,
    "will_fall_asleep": 0,  # Yawn
    "grounded": 0,  # Smack Down
    "crit_stage_bonus": 0,  # Focus Energy +2, Dragon Cheer +1
}

CONDITION_COLUMNS: dict[str, float] = {
    # Covers side conditions, field effects, weather and terrain
    "is_side_condition": 0,
    "is_field_effect": 0,
    "is_weather": 0,
    "is_terrain": 0,
    "base_duration_turns": 0,  # 0 = until removed
    "speed_mult": 1.0,  # Tailwind 2.0
    "reverses_speed_order": 0,  # Trick Room
    "physical_damage_taken_mult": 1.0,  # Reflect 2732/4096 in doubles
    "special_damage_taken_mult": 1.0,  # Light Screen 2732/4096 in doubles
    "blocks_spread_moves": 0,  # Wide Guard
    "blocks_priority_moves": 0,  # Quick Guard
    "hazard_damage_fraction": 0,  # Stealth Rock 1/8 x rock effectiveness
    "hazard_uses_rock_effectiveness": 0,
    "hazard_layers_max": 0,
    "hazard_speed_drop": 0,  # Sticky Web -1
    "hazard_inflicts_poison": 0,
    **_cols("attack_mult_", TYPES, 1.0),  # Sun fire 1.5 / water 0.5
    "end_of_turn_damage_fraction": 0,  # Sandstorm 1/16
    **_cols("end_of_turn_damage_immune_", TYPES, 0),
    **_cols("defense_mult_for_type_", ["rock_spd", "ice_def"], 1.0),  # Sand rock spd 1.5, Snow ice def 1.5
    "grounded_heal_per_turn_fraction": 0,  # Grassy Terrain 1/16
    "blocks_status_for_grounded": 0,  # Misty / Electric (sleep)
    "blocks_priority_for_grounded": 0,  # Psychic Terrain
    "grounds_all": 0,  # Gravity
    "accuracy_mult": 1.0,  # Gravity 5/3
    "swaps_def_and_spd": 0,  # Wonder Room
    "disables_items": 0,  # Magic Room
    "blocks_status": 0,  # Safeguard
}

TABLES = {
    "items": ("item_features.json", ITEM_COLUMNS),
    "abilities": ("ability_features.json", ABILITY_COLUMNS),
    "effects": ("effect_features.json", EFFECT_COLUMNS),
    "conditions": ("condition_features.json", CONDITION_COLUMNS),
}


def load_table(name: str) -> tuple[list[str], dict[str, list[float]]]:
    """Returns (column names, {id: full numeric row}) for one table. Unknown column
    names or non-numeric values in the curated file raise an error."""
    file_name, columns = TABLES[name]
    with open(GAME_DATA_PATH / file_name, encoding="utf-8") as f:
        sparse: dict[str, dict[str, float]] = json.load(f)
    rows = {}
    for entry_id, values in sparse.items():
        unknown = set(values) - set(columns)
        if unknown:
            raise ValueError(f"{file_name}: {entry_id} has unknown columns {sorted(unknown)}")
        for column, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{file_name}: {entry_id}.{column} must be a number, got {value!r}")
        rows[entry_id] = [float(values.get(column, default)) for column, default in columns.items()]
    return list(columns), rows


def lookup(rows: dict[str, list[float]], entry_id: str | None) -> list[float]:
    """Feature row for an ID from a battle record. A missing item (None) uses the
    'null' row; an ID with no row raises KeyError so gaps in a table are never silent."""
    return rows["null" if entry_id is None else entry_id]
