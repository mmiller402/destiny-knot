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


def embed_battle(battle: AbstractBattle) -> dict:
    assert isinstance(battle, DoubleBattle)

    if battle.teampreview:
        return embed_teampreview(battle)
    return embed_global(battle)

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
    opp_pokemons += [np.zeros(pokemon_obs_len, dtype=np.float32)] * (
        6 - len(opp_pokemons)
    )
    return np.concatenate(
        [np.concatenate([glob, side, p]) for p in pokemons]
        + [np.concatenate([glob, opp_side, p]) for p in opp_pokemons],
        dtype=np.float32,
    )


def embed_global(battle: DoubleBattle) -> dict:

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

    # Combine data
    global_data = {
        "weather": weather,
        "field": field,
        "side_1": embed_side(battle),
        "side_2": embed_side(battle, True),
    }

    return global_data


def embed_side(battle: DoubleBattle, opp: bool = False) -> dict:

    # Conditions
    condition = (
        {f"{c.name.lower()}": battle.side_conditions[c] for c in battle.side_conditions}
        if not opp
        else {
            f"{c.name.lower()}": battle.opponent_side_conditions[c]
            for c in battle.opponent_side_conditions
        }
    )

    # Pokemon
    pokemon = (
        [
            [embed_pokemon(p) for p in list(battle.team.values()) if p.active],
            [embed_pokemon(p) for p in list(battle.team.values()) if not p.active],
        ]
        if not opp
        else [
            [embed_pokemon(p) for p in list(battle.opponent_team.values()) if p.active],
            [
                embed_pokemon(p)
                for p in list(battle.opponent_team.values())
                if not p.active
            ],
        ]
    )

    # Combine data
    side_data = {
        "used_mega": (
            battle.used_mega_evolve if not opp else battle.opponent_used_mega_evolve
        ),
        "condition": condition,
        "active": pokemon[0],
        "bench": pokemon[1],
    }

    return side_data


def embed_pokemon(pokemon: Pokemon) -> dict:
    """Embed a Pokemon's stats, moves, status, and effects."""

    static = embed_pokemon_static(pokemon)
    dynamic = embed_pokemon_dynamic(pokemon)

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
    effects = [
        (min(pokemon.effects[e], 8) / 8 if e in pokemon.effects else 0) for e in Effect
    ]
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


def embed_pokemon_static(pokemon: Pokemon) -> dict:

    moves = [m for m in list(pokemon.moves.values())]
    moves += ["unknown" for i in range(4 - len(moves))]

    pokemon_static_data = {
        "name": pokemon.name,
        **{
            f"move_{i}_id": embed_move_static(m)["id"] if m != "unknown" else "unknown"
            for i, m in enumerate(moves)
        },
    }

    return pokemon_static_data


def embed_pokemon_dynamic(pokemon: Pokemon) -> dict:

    pokemon_dynamic_data = {
        "ability_id": abilities.index(
            "null" if pokemon.ability is None else pokemon.ability
        ),
        "item_id": items.index("null" if pokemon.item is None else pokemon.item),
        "active": pokemon.active,
        "hp_fraction": pokemon.current_hp_fraction,
        "first_turn": pokemon.first_turn,
        "protect_counter": pokemon.protect_counter,
        "must_recharge": pokemon.must_recharge,
        "preparing": pokemon.preparing,
        "effects": {f"{e.name.lower()}": pokemon.effects[e] for e in pokemon.effects},
        "status": {"id": pokemon.status.name if pokemon.status else "none"},
        "boosts": pokemon.boosts,
        **{
            f"move_{i}": embed_move_dynamic(m)
            for i, m in enumerate(list(pokemon.moves.values()))
        },
    }

    return pokemon_dynamic_data


def embed_move_static(move: Move) -> dict:

    move_static_data = {
        "id": moves.index(move.id),
    }

    return move_static_data


def embed_move_dynamic(move: Move) -> dict:

    move_dynamic_data = {
        "pp_fraction": move.current_pp / move.max_pp,
        "is_last_used": move.is_last_used,
    }

    return move_dynamic_data


def embed_teampreview(battle: DoubleBattle) -> dict:
    return {"phase": "teampreview"}
