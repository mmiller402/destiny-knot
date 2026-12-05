import asyncio
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable

import numpy as np
import numpy.typing as npt
import torch
from poke_env.battle import (
    AbstractBattle,
    DoubleBattle,
    Effect,
    Field,
    Move,
    MoveCategory,
    Pokemon,
    PokemonGender,
    PokemonType,
    SideCondition,
    STACKABLE_CONDITIONS,
    Status,
    Target,
    Weather,
)
from poke_env.data import to_id_str
from poke_env.environment import DoublesEnv
from poke_env.player import BattleOrder, DefaultBattleOrder, Player

# from stable_baselines3 import PPO
# from stable_baselines3.common.policies import BasePolicy

# from vgc_bench.src.policy import MaskedActorCriticPolicy
# from vgc_bench.src.teams import RandomTeamBuilder
# from vgc_bench.src.utils import (
#     abilities,
#     get_reg_from_format,
#     items,
#     move_obs_len,
#     moves,
#     pokemon_obs_len,
# )

# Index lookups
WEATHER_TO_INDEX = {w: i for i, w in enumerate(Weather)}
TERRAINS = [f for f in Field if f.is_terrain]
TERRAIN_TO_INDEX = {t: i for i, t in enumerate(TERRAINS)}
OTHER_FIELDS = [f for f in Field if f not in TERRAINS]

CONDITION_WO_DURATION = [
    SideCondition.SPIKES,
    SideCondition.TOXIC_SPIKES,
    SideCondition.STEALTH_ROCK,
    SideCondition.STICKY_WEB,
]

# Game data
data_path = Path(__file__).resolve().parents[2] / "data"
with open(data_path / "game_data" / "abilities.json", "r") as f:
    abilities: list[str] = json.load(f)
with open(data_path / "game_data" / "items.json", "r") as f:
    items: list[str] = json.load(f)
with open(data_path / "game_data" / "moves.json", "r") as f:
    moves: list[str] = json.load(f)


def embed_battle(
    battle: AbstractBattle, static_mons: list[Pokemon], opp_static_mons: list[Pokemon]
) -> dict:
    assert isinstance(battle, DoubleBattle)

    if battle.teampreview:
        return embed_teampreview(battle, static_mons, opp_static_mons)
    return embed_global(battle, static_mons, opp_static_mons)

    glob = PolicyPlayer.embed_global(battle)
    side = PolicyPlayer.embed_side(battle, fake_rating)
    opp_fake_rating = None if fake_rating is None else 0
    opp_side = PolicyPlayer.embed_side(battle, opp_fake_rating, opp=True)
    a1, a2 = battle.active_pokemon
    o1, o2 = battle.opponent_active_pokemon
    pokemons = [
        embed_pokemon(
            p,
            i,
            from_opponent=False,
            active_a=a1 is not None and p.name == a1.name,
            active_b=a2 is not None and p.name == a2.name,
        )
        for i, p in enumerate(battle.team.values())
    ]
    pokemons += [np.zeros(pokemon_obs_len, dtype=np.float32)] * (6 - len(pokemons))
    opp_pokemons = [
        PolicyPlayer.embed_pokemon(
            p,
            i,
            from_opponent=True,
            active_a=o1 is not None and p.name == o1.name,
            active_b=o2 is not None and p.name == o2.name,
        )
        for i, p in enumerate(battle.opponent_team.values())
    ]
    opp_pokemons += [np.zeros(pokemon_obs_len, dtype=np.float32)] * (6 - len(opp_pokemons))
    return np.concatenate(
        [np.concatenate([glob, side, p]) for p in pokemons]
        + [np.concatenate([glob, opp_side, p]) for p in opp_pokemons],
        dtype=np.float32,
    )


def embed_global(
    battle: DoubleBattle, static_mons: list[Pokemon], opp_static_mons: list[Pokemon]
) -> dict:

    # Weather
    weather = {
        f"{w.name.lower()}_turns_active": (min(battle.turn - battle.weather[w], 8))
        for w in battle.weather
    }

    # Terrain
    field = {
        f"{f.name.lower()}_turns_active": (min(battle.turn - battle.fields[f], 8))
        for f in battle.fields
    }

    # Get legal actions for pokemon
    mask_1 = DoublesEnv.get_action_mask_individual(battle, 0)
    mask_2 = DoublesEnv.get_action_mask_individual(battle, 1)
    action_space = {
        "total": DoublesEnv.get_action_space_size(battle.gen),
        "pokemon_1": mask_1,
        "pokemon_2": mask_2,
    }

    # Combine data
    global_data = {
        "teampreview": False,
        "weather": weather,
        "field": field,
        "force_switch": battle.force_switch,
        "available_moves": {
            "mon_1": [move.id for move in battle.available_moves[0]],
            "mon_2": [move.id for move in battle.available_moves[1]],
        },
        "action_space": action_space,
        "side_1": embed_side(battle, static_mons),
        "side_2": embed_side(battle, opp_static_mons, True),
    }

    return global_data


def embed_side(battle: DoubleBattle, static_mons: list[Pokemon], opp: bool = False) -> dict:

    # Conditions
    c = battle.side_conditions if not opp else battle.opponent_side_conditions
    conditions = {
        f"{cnd.name.lower()}_turns_active": (min(battle.turn - c[cnd], 8)) if cnd in c else 0
        for cnd in SideCondition
        if cnd not in STACKABLE_CONDITIONS and cnd is not SideCondition.UNKNOWN
    }
    conditions |= {
        f"{cnd.name.lower()}_stacks": c[cnd] if cnd in c else 0 for cnd in STACKABLE_CONDITIONS
    }

    # Pokemon
    # Array of (dynamic, static), plus whether it is active (mons[0] = active, mons[1] = bench)
    mons: list[list[tuple[Pokemon | None, Pokemon]]] = [
        [],
        [],
    ]
    for static_mon in static_mons:
        active_equivalent = (
            equivalent_mon(static_mon, battle.team.values())
            if not opp
            else equivalent_mon(static_mon, battle.opponent_team.values())
        )
        if not active_equivalent or not active_equivalent.active:
            mons[1].append((active_equivalent, static_mon))
        else:
            mons[0].append((active_equivalent, static_mon))

    pokemon_data = [
        [embed_pokemon(*p) for p in mons[0]],
        [embed_pokemon(*p) for p in mons[1]],
    ]

    # Combine data
    side_data = {
        "used_mega": (battle.used_mega_evolve if not opp else battle.opponent_used_mega_evolve),
        "conditions": conditions,
        "active": pokemon_data[0],
        "bench": pokemon_data[1],
    }

    return side_data


def embed_pokemon(pokemon: Pokemon, static_mon: Pokemon) -> dict:
    """Embed a Pokemon's stats, moves, status, and effects."""

    static = embed_pokemon_static(static_mon)
    dynamic = embed_pokemon_dynamic(pokemon, static_mon)

    pokemon_data = {
        "static": static,
        "dynamic": dynamic,
    }

    return pokemon_data

    assert from_opponent or not pokemon.revealed or pokemon.selected_in_teampreview
    # (mostly) stable fields
    ability_id = abilities.index("null" if pokemon.ability is None else pokemon.ability)
    item_id = items.index("null" if pokemon.item is None else pokemon.item)
    move_list = list(pokemon.moves.values())[-4:]
    move_ids = [moves.index(move.id) for move in move_list]
    move_ids += [0] * (4 - len(move_ids))
    move_embeds = [PolicyPlayer.embed_move(move) for move in move_list]
    move_embeds += [np.zeros(move_obs_len, dtype=np.float32)] * (4 - len(move_embeds))
    move_embeds = np.concatenate(move_embeds)
    types = [float(t in pokemon.base_types) for t in PokemonType]
    tera_type = [float(t == pokemon.tera_type) for t in PokemonType]
    base_stats = [s / 255 for s in pokemon.base_stats.values()]
    if from_opponent:
        stats = [-1] * 6
    else:
        stats = [s / 255 for s in pokemon.stats.values() if s is not None]
        assert len(stats) == 6
    gender = [float(g == pokemon.gender) for g in PokemonGender]
    weight = pokemon.weight / 1000
    # volatile fields
    hp_frac = pokemon.current_hp_fraction
    revealed = float(pokemon.revealed)
    in_draft = float(pokemon.selected_in_teampreview)
    status = [float(s == pokemon.status) for s in Status]
    status_counter = pokemon.status_counter / 16
    boosts = [b / 6 for b in pokemon.boosts.values()]
    effects = [(min(pokemon.effects[e], 8) / 8 if e in pokemon.effects else 0) for e in Effect]
    first_turn = float(pokemon.first_turn)
    protect_counter = pokemon.protect_counter / 5
    must_recharge = float(pokemon.must_recharge)
    preparing = float(pokemon.preparing)
    gimmicks = [float(s) for s in [pokemon.is_dynamaxed, pokemon.is_terastallized]]
    pos_onehot = [float(pos == i) for i in range(6)]
    return np.array(
        [
            ability_id,
            item_id,
            *move_ids,
            *move_embeds,
            *types,
            *tera_type,
            *base_stats,
            *stats,
            *gender,
            weight,
            hp_frac,
            revealed,
            in_draft,
            *status,
            status_counter,
            *boosts,
            *effects,
            first_turn,
            protect_counter,
            must_recharge,
            preparing,
            *gimmicks,
            float(active_a),
            float(active_b),
            *pos_onehot,
            float(from_opponent),
        ],
        dtype=np.float32,
    )


def embed_move(move: Move) -> npt.NDArray[np.float32]:
    """Embed a move's power, accuracy, type, and special properties."""
    power = move.base_power / 250
    acc = move.accuracy / 100
    category = [float(c == move.category) for c in MoveCategory]
    target = [float(t == move.target) for t in Target]
    priority = (move.priority + 7) / 12
    crit_ratio = move.crit_ratio
    drain = move.drain
    force_switch = float(move.force_switch)
    recoil = move.recoil
    self_destruct = float(move.self_destruct is not None)
    self_switch = float(move.self_switch is not False)
    pp = move.max_pp / 64
    pp_frac = move.current_pp / move.max_pp
    is_last_used = float(move.is_last_used)
    move_type = [float(t == move.type) for t in PokemonType]
    return np.array(
        [
            power,
            acc,
            *category,
            *target,
            priority,
            crit_ratio,
            drain,
            force_switch,
            recoil,
            self_destruct,
            self_switch,
            pp,
            pp_frac,
            is_last_used,
            *move_type,
        ]
    )


def embed_pokemon_static(static_mon: Pokemon) -> dict:

    moves = [m for m in list(static_mon.moves.values())]
    moves += ["unknown" for _ in range(4 - len(moves))]

    pokemon_static_data = {
        "species": static_mon.species,
        "type_1": static_mon.type_1.name.lower(),
        "type_2": static_mon.type_2.name.lower() if static_mon.type_2 else "none",
        "gender": static_mon.gender.name.lower(),
        **{f"move_{i}": m.id for i, m in enumerate(moves)},
    }

    return pokemon_static_data


def embed_pokemon_dynamic(pokemon: Pokemon | None, static_mon: Pokemon) -> dict:

    pokemon_dynamic_data = {}

    if not pokemon:
        ability = "unknown" if static_mon.base_ability is None else static_mon.ability
        item = static_mon.item
        effects = {
            e.name.lower(): static_mon.effects[e] if e in static_mon.effects else 0 for e in Effect
        }
        moves = {
            f"move_{i}": embed_move_dynamic(m)
            for i, m in enumerate(list(static_mon.moves.values()))
        }
        pokemon_dynamic_data = {
            "base_stats": static_mon.base_stats,
            "ability": ability,
            "item": item,
            "active": False,
            "hp_fraction": 1.0,
            "first_turn": False,
            "protect_counter": 0,
            "must_recharge": False,
            "preparing": False,
            "effects": effects,
            "status": "none",
            "boosts": static_mon.boosts,
            **moves,
        }
        return pokemon_dynamic_data

    ability = ""
    if pokemon.ability is None:
        ability = "unknown" if static_mon.base_ability is None else "none"
    else:
        ability = pokemon.ability
    item = (
        static_mon.item
        if pokemon.item == "unknown_item"
        else (pokemon.item if pokemon.item else "none")
    )
    effects = {e.name.lower(): pokemon.effects[e] if e in pokemon.effects else 0 for e in Effect}
    moves = {f"move_{i}": embed_move_dynamic(m) for i, m in enumerate(list(pokemon.moves.values()))}
    pokemon_dynamic_data = {
        "base_stats": pokemon.base_stats,
        "ability": ability,
        "item": item,
        "active": pokemon.active,
        "hp_fraction": pokemon.current_hp_fraction,
        "first_turn": pokemon.first_turn,
        "protect_counter": pokemon.protect_counter,
        "must_recharge": pokemon.must_recharge,
        "preparing": pokemon.preparing,
        "effects": effects,
        "status": pokemon.status.name if pokemon.status else "none",
        "boosts": pokemon.boosts,
        **moves,
    }
    return pokemon_dynamic_data


def embed_move_dynamic(move: Move) -> dict:

    move_dynamic_data = {
        "pp_fraction": move.current_pp / move.max_pp,
        "is_last_used": move.is_last_used,
    }

    return move_dynamic_data


def embed_teampreview(battle: DoubleBattle, static_mons: list[Pokemon], opp_static_mons) -> dict:

    mons = [embed_pokemon(None, mon) for mon in static_mons]
    opp_mons = [embed_pokemon(None, mon) for mon in opp_static_mons]
    return {"teampreview": True, "pokemon": mons, "opp_pokemon": opp_mons}


def equivalent_mon(mon: Pokemon | None, arr: list[Pokemon]) -> Pokemon | None:
    """Returns arr's equivalent of mon, by species, finding both base form/mega
    Args:
        mon (Pokemon): The pokemon you want to find the equivalent of
        arr (list[Pokemon]): The array of pokemon you are searching
    Returns:
        Pokemon | None: The pokemon you are looking for, or None if it doesn't exist
    """
    if not mon:
        return None
    return next((p for p in arr if p.base_species == mon.base_species), None)
