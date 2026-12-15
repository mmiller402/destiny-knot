"""
Player-POV state embedding for Destiny Knot.

Turns poke-env battle objects into JSON-friendly dicts that contain only what
the point-of-view (POV) player could know at a decision point. All numbers are
stored raw (natural units); scaling happens at training time.

Layout (see logs_to_data.py for the full record):
- team sheets: static open-team-sheet info for all 12 Pokemon, stored once per battle
- states: dynamic battle info at each decision, referencing team-sheet slots (1-6)
- actions: per active slot, a structured action plus an index into a 47-option space
"""

import json
from functools import lru_cache
from math import floor
from pathlib import Path
from typing import Any

from poke_env.battle import SPECIAL_MOVES, DoubleBattle, Effect, Field, Move, MoveCategory, Pokemon, PokemonType
from poke_env.battle.double_battle import _SHOWDOWN_TARGET_SLOTS
from poke_env.data import GenData, to_id_str

GEN = 9
GEN_DATA = GenData.from_gen(GEN)
POKEDEX: dict[str, dict] = GEN_DATA.pokedex
NATURES: dict[str, dict] = GEN_DATA.natures
STATS = ["hp", "atk", "def", "spa", "spd", "spe"]

# Pokemon Champions: Stat Points replace EVs/IVs. Max 32 SP per stat, IVs fixed at max.
# At level 50: HP = base + 75 + SP, other stats = floor((base + 20 + SP) * nature)
MAX_SP_PER_STAT = 32

# Action space per active slot (poke-env doubles layout without Z-Move/Dynamax/Tera):
#   0 = pass, 1-6 = switch to team-sheet slot, 7-26 = move 1-4 x target -2..2,
#   27-46 = same moves with Mega Evolution
ACTION_SPACE_SIZE = 47
MEGA_OFFSET = 20

# Effects that stop a Pokemon from switching out (unless it is a Ghost type or holds Shed Shell)
TRAPPING_EFFECTS = {
    Effect.TRAPPED,
    Effect.PARTIALLY_TRAPPED,
    Effect.BIND,
    Effect.WRAP,
    Effect.CLAMP,
    Effect.FIRE_SPIN,
    Effect.WHIRLPOOL,
    Effect.SAND_TOMB,
    Effect.INFESTATION,
    Effect.MAGMA_STORM,
    Effect.SNAP_TRAP,
    Effect.THUNDER_CAGE,
    Effect.INGRAIN,
    Effect.NO_RETREAT,
    Effect.OCTOLOCK,
}
CHOICE_ITEMS = {"choiceband", "choicescarf", "choicespecs"}
NO_CONSECUTIVE_USE_MOVES = {"gigatonhammer", "bloodmoon"}

# Pokemon Champions move changes from Showdown's Champions mod (built by build_champions_data.py)
GAME_DATA_PATH = Path(__file__).resolve().parent / "game_data"
with open(GAME_DATA_PATH / "champions_move_overrides.json", encoding="utf-8") as _f:
    CHAMPIONS_MOVE_OVERRIDES: dict[str, dict] = json.load(_f)
MAX_BASE_PP = 20

# Move table fields that only describe other game modes or are just names
_MOVE_FIELDS_TO_DROP = {"name", "num", "contestType", "zMove", "maxMove", "isZ", "isMax", "isNonstandard"}


def _build_mega_stones() -> dict[str, list[str]]:
    """Maps mega stone item id -> the mega species ids it unlocks, from the pokedex's
    requiredItem field (Meowsticite unlocks both Meowstic-M-Mega and Meowstic-F-Mega)."""
    stones: dict[str, list[str]] = {}
    for species_id, entry in POKEDEX.items():
        forme = entry.get("forme") or ""
        if "Mega" in forme and entry.get("requiredItem"):
            stones.setdefault(to_id_str(entry["requiredItem"]), []).append(species_id)
    return stones


MEGA_STONES = _build_mega_stones()
MEGA_SPECIES = {species for megas in MEGA_STONES.values() for species in megas}


# ---------------------------------------------------------------------------
# Static data (team sheets)
# ---------------------------------------------------------------------------


def _strip_callbacks(value: Any) -> Any:
    """Removes code-only entries from Showdown data. poke-env stores callbacks as
    'onHit': 'onHit' or 'basePowerCallback': 'basePowerCallback', and event hooks
    carry engine ordering numbers like 'onSideResidualOrder'; none of it is move data."""
    if isinstance(value, dict):
        return {
            k: _strip_callbacks(v)
            for k, v in value.items()
            if not (isinstance(v, str) and v == k)
            and not k.endswith("Callback")
            and not (k.startswith("on") and k[2:3].isupper())
        }
    if isinstance(value, list):
        return [_strip_callbacks(v) for v in value]
    return value


def _merge_override(base: dict, override: dict) -> dict:
    """Applies a Showdown mod override: {"__remove__": true} deletes a field, a dict with
    "inherit" merges into the base dict, anything else replaces the base value."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and value.get("__remove__"):
            result.pop(key, None)
        elif isinstance(value, dict) and value.get("inherit") and isinstance(base.get(key), dict):
            result[key] = _merge_override(base[key], {k: v for k, v in value.items() if k != "inherit"})
        else:
            result[key] = value
    return result


@lru_cache(maxsize=None)
def champions_move_entry(move_id: str) -> dict:
    """poke-env's Gen 9 move entry with Showdown's Champions mod changes applied
    (base PP is capped at 20 by the mod's init script)."""
    entry = _merge_override(Move(move_id, gen=GEN).entry, CHAMPIONS_MOVE_OVERRIDES.get(move_id, {}))
    entry["pp"] = min(entry["pp"], MAX_BASE_PP)
    return entry


def champions_max_pp(entry: dict) -> int:
    """Champions mod calculatePP: (pp / 5 + 1) * 4, unless the move can't get PP boosts."""
    return entry["pp"] if entry.get("noPPBoosts") else int((entry["pp"] / 5 + 1) * 4)


def current_pp(move: Move) -> int:
    """Remaining PP under Champions rules. poke-env counts PP from its own max (pp * 8/5);
    the PP used so far is the same either way."""
    used = move.max_pp - move.current_pp
    return max(champions_max_pp(champions_move_entry(move.id)) - used, 0)


def move_static(move_id: str) -> dict:
    """All data fields of a move from Showdown's move table with Champions changes applied
    (callbacks and other-mode fields removed), plus two numeric flags for behaviour that only
    exists as code: power_varies (power computed in battle) and type_varies (type computed in battle)."""
    entry = champions_move_entry(move_id)
    data = {k: v for k, v in entry.items() if k not in _MOVE_FIELDS_TO_DROP}
    data = _strip_callbacks(data)
    return {
        "id": move_id,
        **data,
        "max_pp": champions_max_pp(entry),
        "power_varies": int(any(k in entry for k in ("basePowerCallback", "onBasePower"))),
        "type_varies": int("onModifyType" in entry),
    }


def nature_multipliers(nature: str | None) -> dict[str, float]:
    entry = NATURES.get(to_id_str(nature) if nature else "serious", NATURES["serious"])
    return {stat: entry[stat] for stat in STATS[1:]}


def _apply_nature(value: int, multiplier: float) -> int:
    # Integer math so 1.1 / 0.9 never produce floating point rounding errors
    if multiplier > 1:
        return floor(value * 11 / 10)
    if multiplier < 1:
        return floor(value * 9 / 10)
    return value


def stat_range(base_stats: dict[str, int], nature: str | None) -> dict[str, list[int]]:
    """Level-50 [min, max] for each stat: 0 Stat Points to 32 Stat Points in that stat."""
    multipliers = nature_multipliers(nature)
    ranges = {"hp": [base_stats["hp"] + 75, base_stats["hp"] + 75 + MAX_SP_PER_STAT]}
    for stat in STATS[1:]:
        ranges[stat] = [
            _apply_nature(base_stats[stat] + 20, multipliers[stat]),
            _apply_nature(base_stats[stat] + 20 + MAX_SP_PER_STAT, multipliers[stat]),
        ]
    return ranges


def species_data(species_id: str, nature: str | None) -> dict:
    """Species identifier plus its stats, types and weight."""
    entry = POKEDEX[to_id_str(species_id)]
    base_stats = {stat: entry["baseStats"][stat] for stat in STATS}
    return {
        "species": to_id_str(species_id),
        "types": [t.lower() for t in entry["types"]],
        "base_stats": base_stats,
        "stat_range": stat_range(base_stats, nature),
        "weight_kg": entry.get("weightkg"),
    }


def mega_form(mon: Pokemon) -> dict | None:
    """Data for the Mega form this Pokemon's held item unlocks, if any."""
    candidates = [
        species
        for species in MEGA_STONES.get(mon.item or "", [])
        if to_id_str(POKEDEX[species]["baseSpecies"]) == mon.base_species
    ]
    if len(candidates) > 1:
        # Gendered Mega forms ("M-Mega" / "F-Mega")
        gender = "F" if mon.gender is not None and mon.gender.name == "FEMALE" else "M"
        candidates = [s for s in candidates if POKEDEX[s]["forme"].startswith(gender)] or candidates
    if not candidates:
        return None
    mega_species = candidates[0]
    return {
        **species_data(mega_species, mon.nature),
        "ability": to_id_str(POKEDEX[mega_species]["abilities"]["0"]),
    }


def team_sheet_entry(slot: int, mon: Pokemon) -> dict:
    """Open team sheet info for one Pokemon: species, ability, item, moves, nature."""
    return {
        "slot": slot,
        **species_data(mon.species, mon.nature),
        "nature": to_id_str(mon.nature) if mon.nature else None,
        "nature_multipliers": nature_multipliers(mon.nature),
        "gender": mon.gender.name.lower() if mon.gender else None,
        "level": mon.level,
        "ability": mon.ability,
        "item": mon.item,
        "mega": mega_form(mon),
        "moves": [move_static(move_id) for move_id in mon.moves],
    }


# ---------------------------------------------------------------------------
# Dynamic data (battle states)
# ---------------------------------------------------------------------------


class BattleContext:
    """Per-battle info that is fixed once team sheets are known, plus trackers for
    things poke-env does not record (last move used, Disable; and, for the search's simulated
    positions only, Mega Evolution, fainted counts and hits taken)."""

    def __init__(self, battle: DoubleBattle, own_brought: dict[int, str]):
        self.own_mons: list[Pokemon] = list(battle.team.values())
        self.opp_mons: list[Pokemon] = list(battle.opponent_team.values())
        self.own_sheet = [team_sheet_entry(i, m) for i, m in enumerate(self.own_mons, start=1)]
        self.opp_sheet = [team_sheet_entry(i, m) for i, m in enumerate(self.opp_mons, start=1)]
        self.own_brought = own_brought  # slot -> "yes" / "no" / "unknown"
        self.last_move: dict[int, str] = {}  # id(mon) -> move id last used since switching in
        self.disabled_move: dict[int, str] = {}  # id(mon) -> disabled move id
        # For the search's simulator only (not network inputs):
        self.mega_evolved: set[int] = set()  # id(mon) of Pokemon that Mega Evolved (poke-env keeps the base species)
        self.fainted: dict[str, int] = {}  # role ("p1" / "p2") -> its Pokemon fainted so far
        self.fallen_at_entry: dict[int, int] = {}  # id(mon) -> its side's fainted count when it last switched in (Supreme Overlord)
        self.times_hit: dict[int, int] = {}  # id(mon) -> hits taken from other Pokemon's moves (Rage Fist)
        self.mover: str | None = None  # the Pokemon whose move is being played out (for counting hits)

    def sheet_moves(self, mon: Pokemon, own: bool) -> list[str]:
        mons, sheet = (self.own_mons, self.own_sheet) if own else (self.opp_mons, self.opp_sheet)
        return [m["id"] for m in sheet[mons.index(mon)]["moves"]]


def showdown_hp_percent(mon: Pokemon) -> int:
    """HP as Showdown shows it to spectators in Gen 9: ceil(100 * hp / max), and 99 rather than
    100 when not at full HP (sim/pokemon.ts getHealth). Replays only contain this value, so live
    play (where the player sees its own exact HP) is converted to it as well."""
    hp, max_hp = mon.current_hp or 0, mon.max_hp or 0
    if max_hp <= 0 or hp <= 0:
        return 0
    if max_hp == 100:  # already a percentage (opponents, replays)
        return hp
    percent = -(-100 * hp // max_hp)
    return 99 if percent == 100 and hp < max_hp else percent


def _effects(mon: Pokemon) -> list[dict]:
    """Active volatile effects. 'count' is poke-env's counter: turns active for
    turn-counted effects, times applied for action-counted ones, otherwise 0."""
    return [{"id": effect.name.lower(), "count": count} for effect, count in mon.effects.items()]


def pokemon_dynamic(mon: Pokemon, ctx: BattleContext, own: bool) -> dict:
    """Everything about a Pokemon that can change during battle."""
    temp_ability = getattr(mon, "temporary_ability", None)
    moves = []
    for move_id in ctx.sheet_moves(mon, own):
        move = mon.moves.get(move_id)
        moves.append(
            {
                "id": move_id,
                "pp": current_pp(move) if move else None,
                "max_pp": champions_max_pp(champions_move_entry(move_id)) if move else None,
                "is_last_used": ctx.last_move.get(id(mon)) == move_id,
                "is_disabled": ctx.disabled_move.get(id(mon)) == move_id,
            }
        )
    form = species_data(mon.species, mon.nature)
    form["types"] = [t.name.lower() for t in mon.types if t is not None]
    sheet = (ctx.own_sheet if own else ctx.opp_sheet)[
        (ctx.own_mons if own else ctx.opp_mons).index(mon)
    ]
    return {
        "form": form,
        "is_mega": to_id_str(mon.species) in MEGA_SPECIES,
        "ability": temp_ability or mon.ability,
        "item": mon.item or None,
        "item_lost": bool(sheet["item"]) and not mon.item,
        "hp_percent": showdown_hp_percent(mon),
        "status": mon.status.name.lower() if mon.status else None,
        "status_counter": mon.status_counter,
        "boosts": dict(mon.boosts),
        "effects": _effects(mon),
        "first_turn": mon.first_turn,
        "protect_counter": mon.protect_counter,
        "must_recharge": mon.must_recharge,
        "preparing": mon.preparing,
        "last_move": ctx.last_move.get(id(mon)),
        "moves": moves,
    }


def _position(mon: Pokemon, active: list[Pokemon | None]) -> str | None:
    if mon.fainted:
        return "fainted"
    if active[0] is mon:
        return "active_a"
    if active[1] is mon:
        return "active_b"
    return None


def side_state(battle: DoubleBattle, ctx: BattleContext, own: bool) -> dict:
    """One side, from the POV player's knowledge.

    Own side: the player knows which 4 they brought (brought = yes / no / unknown
    when the replay never shows the 4th). Opponent side: only Pokemon revealed in
    battle are known to be brought; once 4 are revealed the other 2 are known not
    to be brought.
    """
    mons = ctx.own_mons if own else ctx.opp_mons
    active = battle.active_pokemon if own else battle.opponent_active_pokemon
    conditions = battle.side_conditions if own else battle.opponent_side_conditions

    brought = ctx.own_brought if own else opponent_brought(ctx)

    pokemon = []
    for slot, mon in enumerate(mons, start=1):
        knows_state = brought[slot] != "no" if own else brought[slot] == "yes"
        if brought[slot] == "no":
            position = "not_brought"
        elif brought[slot] == "unknown":
            position = "unknown"
        else:
            position = _position(mon, active) or "bench"
        pokemon.append(
            {
                "slot": slot,
                "brought": brought[slot],
                "revealed": mon.revealed,
                "position": position,
                "dynamic": pokemon_dynamic(mon, ctx, own) if knows_state else None,
            }
        )

    side_conditions = []
    for condition, value in conditions.items():
        if condition.name in ("SPIKES", "TOXIC_SPIKES"):
            side_conditions.append({"id": condition.name.lower(), "stacks": value})
        else:
            side_conditions.append({"id": condition.name.lower(), "turns_active": battle.turn - value})

    return {
        "mega_used": battle.used_mega_evolve if own else battle.opponent_used_mega_evolve,
        "conditions": side_conditions,
        "pokemon": pokemon,
    }


def field_state(battle: DoubleBattle) -> dict:
    weather = [{"id": w.name.lower(), "turns_active": battle.turn - t} for w, t in battle.weather.items()]
    terrain = [
        {"id": f.name.lower(), "turns_active": battle.turn - t} for f, t in battle.fields.items() if f.is_terrain
    ]
    others = [
        {"id": f.name.lower(), "turns_active": battle.turn - t}
        for f, t in battle.fields.items()
        if not f.is_terrain
    ]
    return {
        "weather": weather[0] if weather else None,
        "terrain": terrain[0] if terrain else None,
        "field_effects": others,
    }


def embed_state(battle: DoubleBattle, ctx: BattleContext, decision_type: str) -> dict:
    """Full POV state at a decision point (before that decision is made)."""
    return {
        "turn": battle.turn,
        "decision_type": decision_type,
        "field": field_state(battle),
        "self": side_state(battle, ctx, own=True),
        "opponent": side_state(battle, ctx, own=False),
    }


# ---------------------------------------------------------------------------
# Actions and legal-action masks
# ---------------------------------------------------------------------------


def move_action_index(move_slot: int, target: int, mega: bool) -> int:
    return 7 + 5 * move_slot + (target + 2) + (MEGA_OFFSET if mega else 0)


def opponent_brought(ctx: BattleContext) -> dict[int, str]:
    """What the POV player knows about which opponent Pokemon were brought: revealed ones
    are 'yes'; once 4 are revealed the other 2 are 'no'; otherwise 'unknown'."""
    revealed = {i for i, m in enumerate(ctx.opp_mons, start=1) if m.revealed}
    rest = "no" if len(revealed) >= 4 else "unknown"
    return {i: ("yes" if i in revealed else rest) for i in range(1, len(ctx.opp_mons) + 1)}


def _actives(battle: DoubleBattle, own: bool) -> list[Pokemon | None]:
    return battle.active_pokemon if own else battle.opponent_active_pokemon


def can_mega_evolve(battle: DoubleBattle, mon: Pokemon, own: bool = True) -> bool:
    used = battle.used_mega_evolve if own else battle.opponent_used_mega_evolve
    if used or to_id_str(mon.species) in MEGA_SPECIES:
        return False
    return mega_form(mon) is not None


def is_trapped(battle: DoubleBattle, mon: Pokemon, own: bool = True) -> bool:
    if PokemonType.GHOST in mon.types or mon.item == "shedshell":
        return False
    if any(effect in TRAPPING_EFFECTS for effect in mon.effects):
        return True
    if Field.FAIRY_LOCK in battle.fields:
        return True
    grounded = (
        PokemonType.FLYING not in mon.types and mon.ability != "levitate" and mon.item != "airballoon"
    )
    for foe in _actives(battle, not own):
        if foe is None:
            continue
        if foe.ability == "shadowtag" and mon.ability != "shadowtag":
            return True
        if foe.ability == "arenatrap" and grounded:
            return True
        if foe.ability == "magnetpull" and PokemonType.STEEL in mon.types:
            return True
    return False


def possible_targets(battle: DoubleBattle, move: Move, mon: Pokemon, own: bool = True) -> list[int]:
    """Target positions the acting Pokemon may choose, relative to its own side:
    -1 / -2 = its own side's slot a / b, 1 / 2 = the other side's slot a / b, 0 = no target.
    Own side uses poke-env's rules; the opponent side mirrors them."""
    if own:
        return battle.get_possible_showdown_targets(move, mon)
    if move.id in SPECIAL_MOVES:
        return [0]
    actives = battle.opponent_active_pokemon
    if mon is actives[0]:
        self_pos, ally_pos = -1, -2
    elif mon is actives[1]:
        self_pos, ally_pos = -2, -1
    else:
        raise ValueError(f"{mon.species} is not an active opponent Pokemon")
    if move.non_ghost_target and PokemonType.GHOST not in mon.types:
        return [0]
    if move.id == "pollenpuff" and Effect.HEAL_BLOCK in mon.effects:
        targets = [1, 2]
    else:
        slot_map = {"self": self_pos, "ally": ally_pos, "opp1": 1, "opp2": 2, "empty": 0}
        targets = [slot_map[s] for s in _SHOWDOWN_TARGET_SLOTS[move.target.name]]
    keep = (
        {0}
        | {-1 if key[2] == "a" else -2 for key in battle._opponent_active_pokemon}
        | {1 if key[2] == "a" else 2 for key in battle._active_pokemon}
    )
    return [t for t in targets if t in keep]


def usable_move_ids(battle: DoubleBattle, mon: Pokemon, ctx: BattleContext, own: bool = True) -> set[str]:
    """Moves Showdown would let this Pokemon select, rebuilt from the known state."""
    last = ctx.last_move.get(id(mon))
    usable = set()
    imprisoned = set()
    for foe in _actives(battle, not own):
        if foe is not None and Effect.IMPRISON in foe.effects:
            imprisoned |= set(ctx.sheet_moves(foe, own=not own))
    for move_id in ctx.sheet_moves(mon, own=own):
        move = mon.moves.get(move_id)
        if move is None or current_pp(move) <= 0:
            continue
        if ctx.disabled_move.get(id(mon)) == move_id:
            continue
        if Effect.ENCORE in mon.effects and last is not None and move_id != last:
            continue
        if mon.item in CHOICE_ITEMS and last is not None and move_id != last:
            continue
        if Effect.TORMENT in mon.effects and move_id == last:
            continue
        if move_id in NO_CONSECUTIVE_USE_MOVES and move_id == last:
            continue
        is_status = move.category == MoveCategory.STATUS
        if is_status and (Effect.TAUNT in mon.effects or mon.item == "assaultvest"):
            continue
        if Effect.THROAT_CHOP in mon.effects and "sound" in move.flags:
            continue
        if Effect.HEAL_BLOCK in mon.effects and "heal" in move.flags:
            continue
        if Field.GRAVITY in battle.fields and "gravity" in move.flags:
            continue
        if move_id in imprisoned:
            continue
        usable.add(move_id)
    return usable


def switch_mask_entries(battle: DoubleBattle, ctx: BattleContext, own: bool = True) -> list[int]:
    """Team-sheet slots that side can switch to: alive, on the bench, and brought. For the
    opponent, any Pokemon not known to be left behind counts (the POV player can't tell)."""
    mons = ctx.own_mons if own else ctx.opp_mons
    brought = ctx.own_brought if own else opponent_brought(ctx)
    allowed = {"yes"} if own else {"yes", "unknown"}
    return [
        slot
        for slot, mon in enumerate(mons, start=1)
        if brought.get(slot) in allowed and not mon.fainted and not mon.active
    ]


def legal_mask_turn(battle: DoubleBattle, pos: int, ctx: BattleContext, own: bool = True) -> list[int]:
    """Rebuilt 47-option legal mask for one active slot at a start-of-turn decision."""
    mask = [0] * ACTION_SPACE_SIZE
    mon = _actives(battle, own)[pos]
    if mon is None:
        mask[0] = 1
        return mask
    mega = can_mega_evolve(battle, mon, own)
    usable = usable_move_ids(battle, mon, ctx, own)
    for move_slot, move_id in enumerate(ctx.sheet_moves(mon, own=own)):
        if move_id not in usable:
            continue
        for target in possible_targets(battle, mon.moves[move_id], mon, own):
            mask[move_action_index(move_slot, target, False)] = 1
            if mega:
                mask[move_action_index(move_slot, target, True)] = 1
    if not is_trapped(battle, mon, own):
        for slot in switch_mask_entries(battle, ctx, own):
            mask[slot] = 1
    if sum(mask) == 0:
        mask[0] = 1
    return mask


def legal_mask_force_switch(
    battle: DoubleBattle, must_switch: bool, ctx: BattleContext, own: bool = True
) -> list[int]:
    """Mask for a mid-turn replacement request: switches only, or pass for the other slot."""
    mask = [0] * ACTION_SPACE_SIZE
    if must_switch:
        for slot in switch_mask_entries(battle, ctx, own):
            mask[slot] = 1
    if sum(mask) == 0:
        mask[0] = 1
    return mask
