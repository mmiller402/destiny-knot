"""
Live-battle encoding for the Showdown player.

Builds model inputs from a poke-env DoubleBattle during play through exactly the same path as the
training data: embed_state -> dataset.Encoder -> a one-battle in-memory "shard" -> model_data batch
builders. Labels that only exist in replays (outcome, actions, team preview choices) are filled with
placeholders the models never read at inference.

Legal actions come from Showdown's request (exact), not from the replay-time reconstruction.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from poke_env.battle import SPECIAL_MOVES, DoubleBattle, Pokemon
from poke_env.data import to_id_str
from poke_env.player import PassBattleOrder, SingleBattleOrder

from checkpoint import LoadedModel
from dataset import BATTLE_FIELDS, DECISION_FIELDS, Encoder
from embed_state import ACTION_SPACE_SIZE, BattleContext, embed_state, legal_mask_turn, move_action_index
from model_data import battle_arrays, team_preview_arrays, to_torch

SIDE_KEYS = ("self", "opponent")


@dataclass
class LiveBattle:
    """What the player keeps per battle (one game of a best-of-3)."""

    ctx: BattleContext | None = None
    selected: list[int] = field(default_factory=list)  # team-sheet slots (1-6) brought, leads first
    matched_keys: set[str] = field(default_factory=set)  # team keys already matched to a nickname


# ---------------------------------------------------------------------------
# Keeping poke-env's teams matched to the team sheets
# ---------------------------------------------------------------------------


def match_nickname(battle: DoubleBattle, identifier: str, details: str, matched_keys: set[str]):
    """Open team sheets name Pokemon by species, battle messages by nickname ('p2a: Edward' is a
    Scizor). Before poke-env sees a switch-in for an unknown nickname, re-key the team-sheet Pokemon
    of that species to the nickname so no duplicate Pokemon is created (same rule as the converter)."""
    role = identifier[:2]
    attr = "_team" if role == battle.player_role else "_opponent_team"
    team: dict[str, Pokemon] = getattr(battle, attr)
    nick = identifier.split(": ", 1)[1]
    key = f"{role}: {nick}"
    if key in team or not team:
        return
    species = to_id_str(details.split(",")[0])
    candidates = [(k, m) for k, m in team.items() if k not in matched_keys]
    match = next(((k, m) for k, m in candidates if m.species == species), None) or next(
        ((k, m) for k, m in candidates if species.startswith(m.base_species)), None
    )
    if match is None:
        return
    old_key, mon = match
    mon._name = nick
    matched_keys.add(key)
    setattr(battle, attr, {(key if k == old_key else k): m for k, m in team.items()})


def track_line(battle: DoubleBattle, ctx: BattleContext, parts: list[str]):
    """Last move used and Disable, which poke-env doesn't record (same rules as the converter);
    and, for the search's simulator, Mega Evolution, fainted counts and hits taken."""
    if len(parts) < 3:
        return
    if parts[1] == "faint":
        role = parts[2][:2]
        ctx.fainted[role] = ctx.fainted.get(role, 0) + 1
        return
    if len(parts) < 4:
        return
    if parts[1] in ("switch", "drag"):
        ctx.fallen_at_entry[id(battle.get_pokemon(parts[2]))] = ctx.fainted.get(parts[2][:2], 0)
    elif parts[1] == "-mega":
        ctx.mega_evolved.add(id(battle.get_pokemon(parts[2])))
    elif parts[1] == "-damage" and not any(x.startswith("[from]") for x in parts[4:]):
        # Damage without a source is a move's hit; Showdown counts every hit for Rage Fist
        if ctx.mover is not None and parts[2] != ctx.mover:
            target = id(battle.get_pokemon(parts[2]))
            ctx.times_hit[target] = ctx.times_hit.get(target, 0) + 1
    if parts[1] == "move":
        ctx.mover = parts[2]
    if parts[1] == "move" and not any(x.startswith("[from]") for x in parts[5:]):
        ctx.last_move[id(battle.get_pokemon(parts[2]))] = to_id_str(parts[3])
    elif parts[1] == "-start" and len(parts) > 4 and parts[3] == "Disable":
        ctx.disabled_move[id(battle.get_pokemon(parts[2]))] = to_id_str(parts[4])
    elif parts[1] == "-end" and parts[3] in ("Disable", "move: Disable"):
        ctx.disabled_move.pop(id(battle.get_pokemon(parts[2])), None)


def forget_inactive(ctx: BattleContext):
    for mon in ctx.own_mons + ctx.opp_mons:
        if not mon.active or mon.fainted:
            ctx.last_move.pop(id(mon), None)
            ctx.disabled_move.pop(id(mon), None)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def _placeholder_action(legal: list[int]) -> dict:
    return {"kind": "no_decision", "index": 0, "legal": legal, "illegal_per_mask": False}


def _record(battle: DoubleBattle, ctx: BattleContext, ratings: dict) -> dict:
    # (battle.format may be missing or differ in case; the player's format is the vocabulary key)
    """A converter-style record with only the battle's inputs filled in."""
    return {
        "battle_id": battle.battle_tag[:64],
        "set_id": "live",
        "format": ratings.get("format", ""),
        "pov": battle.player_role,
        "ratings": ratings,
        "team_sheets": {"self": ctx.own_sheet, "opponent": ctx.opp_sheet},
        "team_preview": {"decision": {"leads": ["unknown", "unknown"], "back": ["unknown", "unknown"]}},
        "opponent_brought_final": {i: "unknown" for i in range(1, len(ctx.opp_mons) + 1)},
        "outcome": {"pov_won": False, "ended_by": "faint", "forfeited_by": None, "turns": battle.turn},
        "decisions": [],
    }


def _battle_shard(encoder: Encoder, record: dict) -> dict[str, np.ndarray]:
    row = encoder.battle(record)
    # Two identical rows: team preview builders read the opponent's labels from row ^ 1
    return {f"battle_{name}": np.stack([np.asarray(row[name])] * 2).astype(dtype) for name, (_, dtype) in BATTLE_FIELDS.items()}


def team_preview_batch(model: LoadedModel, battle: DoubleBattle, ctx: BattleContext, ratings: dict) -> dict:
    shard = _battle_shard(Encoder(model.vocabs), _record(battle, ctx, ratings))
    return to_torch(team_preview_arrays(shard, np.array([0]), model.normalize))


def battle_batch(model: LoadedModel, battle: DoubleBattle, ctx: BattleContext, ratings: dict, own_legal) -> dict:
    return to_torch(battle_arrays_for(model, battle, ctx, ratings, own_legal))


def battle_arrays_for(
    model: LoadedModel, battle: DoubleBattle, ctx: BattleContext, ratings: dict, own_legal,
    decision_type: str | None = None, opp_legal=None,
) -> dict[str, np.ndarray]:
    """One row of battle-network inputs as NumPy arrays (concatenate rows to batch positions).
    `decision_type` defaults to what the battle's current request says; `opp_legal` (the opponent's
    per-slot masks) defaults to the mask rebuilt from what the player knows."""
    encoder = Encoder(model.vocabs)
    shard = _battle_shard(encoder, _record(battle, ctx, ratings))
    decision_type = decision_type or ("force_switch" if any(battle.force_switch) else "turn")
    if opp_legal is None:
        opp_legal = [legal_mask_turn(battle, pos, ctx, own=False) for pos in (0, 1)]
    decision = {
        "state": embed_state(battle, ctx, decision_type),
        "actions": [_placeholder_action(m) for m in own_legal],
        "opponent_actions": [_placeholder_action(m) for m in opp_legal],
    }
    row = encoder.decision(decision, 0)
    for name, (_, dtype) in DECISION_FIELDS.items():
        shard[f"decision_{name}"] = np.asarray(row[name])[None].astype(dtype)
    return battle_arrays(shard, np.array([0]), model.normalize, model.vocabs)


# ---------------------------------------------------------------------------
# Legal actions from the request, and turning options into orders
# ---------------------------------------------------------------------------


def request_legal_masks(battle: DoubleBattle, ctx: BattleContext) -> tuple[list[list[int]], list[SingleBattleOrder | None]]:
    """Exact 47-option masks per active slot from Showdown's request, plus a forced order for a
    slot whose only option is a special move outside the option space (Recharge, Struggle)."""
    masks, forced = [], []
    for pos in (0, 1):
        mask = [0] * ACTION_SPACE_SIZE
        forced_order = None
        mon = battle.active_pokemon[pos]
        force = battle.force_switch[pos] if isinstance(battle.force_switch, list) else battle.force_switch
        if force or not any(battle.force_switch):
            for switch in battle.available_switches[pos]:
                mask[ctx.own_mons.index(switch) + 1] = 1
        if mon is not None and not any(battle.force_switch):
            sheet_moves = ctx.sheet_moves(mon, own=True)
            mega = battle.can_mega_evolve[pos]
            for move in battle.available_moves[pos]:
                if move.id in SPECIAL_MOVES or move.id not in sheet_moves:
                    forced_order = forced_order or SingleBattleOrder(move)
                    continue
                for target in battle.get_possible_showdown_targets(move, mon):
                    mask[move_action_index(sheet_moves.index(move.id), target, False)] = 1
                    if mega:
                        mask[move_action_index(sheet_moves.index(move.id), target, True)] = 1
        only_forced = sum(mask) == 0 and forced_order is not None
        if sum(mask) == 0:
            mask[0] = 1  # (a forced slot's mask is "pass", so the model still sees a legal option)
        masks.append(mask)
        forced.append(forced_order if only_forced else None)
    return masks, forced


def option_order(battle: DoubleBattle, ctx: BattleContext, pos: int, index: int) -> SingleBattleOrder:
    """Option index (0-46) for active slot `pos` -> poke-env order."""
    if index == 0:
        return PassBattleOrder()
    if index <= 6:
        return SingleBattleOrder(ctx.own_mons[index - 1])
    offset = index - 7
    mega, move_slot, target = offset // 20, (offset % 20) // 5, (offset % 5) - 2
    mon = battle.active_pokemon[pos]
    move = mon.moves[ctx.sheet_moves(mon, own=True)[move_slot]]
    return SingleBattleOrder(move, mega=bool(mega), move_target=target)


def sample(logits: torch.Tensor, legal: list[int], rng: np.random.Generator) -> tuple[int, np.ndarray]:
    """Samples an option in proportion to the model's probabilities over the legal options."""
    logits = logits.detach().double().numpy().copy()
    allowed = np.asarray(legal, dtype=bool)
    logits[~allowed] = -np.inf
    probs = np.exp(logits - logits[allowed].max())
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs)), probs
