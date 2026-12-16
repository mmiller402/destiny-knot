"""
Decision log: one JSON line per decision the bot makes (team preview, every move choice, every
battle result), written to <log dir>/decisions.jsonl, so odd plays can be traced afterwards. Read
it with show_decisions.py.

A move decision records the position (active Pokemon, HP, status, field), how the move was chosen
("search", "model", or why the search wasn't used), the network's top options, and for a search
every world it played: the opponent's assumed back Pokemon and Stat Points, both sides' candidate
joint actions with the network's priors, the payoff table (our win probability after one turn,
averaged over random seeds) and our solved strategy; then the final mix the move was sampled from.
Options are written as readable labels ("Sneasler: Quick Guard", "Incineroar: Fake Out -> Garchomp").
"""

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from poke_env.battle import DoubleBattle, Pokemon
from poke_env.data import GenData, to_id_str

from embed_state import POKEDEX, BattleContext

MOVES = GenData.from_gen(9).moves


def species_name(mon: Pokemon | None) -> str:
    if mon is None:
        return "empty"
    return POKEDEX.get(to_id_str(mon.species), {}).get("name", mon.species)


def move_name(move_id: str) -> str:
    return MOVES.get(move_id, {}).get("name", move_id)


def option_label(battle: DoubleBattle, ctx: BattleContext, own: bool, pos: int, index: int) -> str:
    """Option index (0-46) of one active slot as text, from our side (own) or the opponent's."""
    actives = battle.active_pokemon if own else battle.opponent_active_pokemon
    foes = battle.opponent_active_pokemon if own else battle.active_pokemon
    mon = actives[pos] if pos < len(actives) else None
    who = species_name(mon) if mon is not None else f"slot {'ab'[pos]}"
    if index == 0:
        return f"{who}: pass"
    if index <= 6:
        mons = ctx.own_mons if own else ctx.opp_mons
        return f"{who}: switch to {species_name(mons[index - 1]) if index <= len(mons) else index}"
    offset = index - 7
    mega, slot, target = offset // 20, (offset % 20) // 5, (offset % 5) - 2
    moves = ctx.sheet_moves(mon, own=own) if mon is not None else []
    text = f"{who}: {'Mega + ' if mega else ''}{move_name(moves[slot]) if slot < len(moves) else f'move {slot + 1}'}"
    if target in (1, 2):
        text += f" -> {species_name(foes[target - 1] if target - 1 < len(foes) else None)}"
    elif target in (-1, -2):
        text += " -> self" if -target - 1 == pos else f" -> ally {species_name(actives[-target - 1])}"
    return text


def joint_label(battle: DoubleBattle, ctx: BattleContext, own: bool, joint) -> str:
    return " | ".join(option_label(battle, ctx, own, pos, int(i)) for pos, i in enumerate(joint))


def _mon_state(mon: Pokemon | None, own: bool) -> str | None:
    if mon is None:
        return None
    hp = round(mon.current_hp_fraction * 100)
    status = f" {mon.status.name.lower()}" if mon.status else ""
    boosts = " ".join(f"{k}{v:+d}" for k, v in mon.boosts.items() if v)
    return f"{species_name(mon)} {hp}%{status}{' ' + boosts if boosts else ''}"


def position(battle: DoubleBattle) -> dict:
    return {
        "own": [_mon_state(m, True) for m in battle.active_pokemon],
        "opp": [_mon_state(m, False) for m in battle.opponent_active_pokemon],
        "own_left": 4 - sum(1 for m in battle.team.values() if m.fainted),
        "opp_left": 4 - sum(1 for m in battle.opponent_team.values() if m.fainted),
        "field": sorted([w.name.lower() for w in battle.weather] + [f.name.lower() for f in battle.fields]),
        "own_side": sorted(c.name.lower() for c in battle.side_conditions),
        "opp_side": sorted(c.name.lower() for c in battle.opponent_side_conditions),
    }


def top_options(battle: DoubleBattle, ctx: BattleContext, pos: int, probs: np.ndarray, k: int = 5) -> list:
    return [[option_label(battle, ctx, True, pos, int(i)), round(float(probs[i]), 4)]
            for i in np.argsort(-probs)[:k] if probs[i] > 0]  # fmt: skip


def label_search(battle: DoubleBattle, ctx: BattleContext, detail: dict) -> dict:
    """The search's detail with option indices replaced by labels."""
    worlds = []
    for w in detail.get("worlds", []):
        worlds.append({
            "weight": w.get("weight", 1),
            "value_before": w["value"],
            "opp_back": [species_name(ctx.opp_mons[s - 1]) for s in w["opp_brought"]],
            "opp_stat_points": {species_name(ctx.opp_mons[int(s) - 1]): "/".join(map(str, sp))
                                for s, sp in w["opp_spreads"].items()},
            "own": [[joint_label(battle, ctx, True, j), p] for j, p in w["own"]],
            "opp": [[joint_label(battle, ctx, False, j), p] for j, p in w["opp"]],
            "payoff": w["payoff"],
            "strategy": w["strategy"],
            "outcomes": w.get("outcomes"),
        })  # fmt: skip
    mix = [[joint_label(battle, ctx, True, j), weight, value] for j, weight, value in detail.get("mix", [])]
    return {"worlds": worlds, "mix": mix}


class DecisionLog:
    """Appends JSON lines to <directory>/decisions.jsonl (thread-safe)."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "decisions.jsonl"
        self.lock = threading.Lock()

    def write(self, record: dict):
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        line = json.dumps(record, ensure_ascii=False, default=_jsonable)
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def live_path(self, battle_tag: str) -> Path:
        return self.directory / f"live-{battle_tag}.json"

    def write_live(self, battle_tag: str, data: dict):
        """Replaces <directory>/live-<battle tag>.json, the decision being searched right now (read by
        the reasoning server for the panel's live view). Best effort: a failed write is skipped."""
        path = self.live_path(battle_tag)
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False, default=_jsonable), encoding="utf-8")
            for _ in range(3):  # Windows refuses to replace a file while it's being read
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    time.sleep(0.05)
        except OSError:
            pass

    def clear_live(self, battle_tag: str):
        for path in (self.live_path(battle_tag), self.live_path(battle_tag).with_suffix(".tmp")):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def _jsonable(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)
