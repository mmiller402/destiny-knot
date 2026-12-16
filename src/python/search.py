"""
Search for Destiny Knot. See MODELS.md "Search".

A one-turn matrix search over Pokemon Showdown's own simulator (sim_worker.js), run at
start-of-turn decisions and end-of-turn replacements: every pair of our top joint actions and the
opponent's is played for one turn with several random seeds; each resulting position is scored by
the value head, and the payoff table is solved for a mixed strategy (regret matching).

Pieces:
- Worlds: the opponent's unrevealed back Pokemon are sampled from the belief head, and every
  opponent Pokemon's hidden Stat Points are sampled from the ladder's spreads for its species and
  nature (spreads.py; `heuristic_spread` when there's too little data). Each world is built in the
  simulator from the observed state.
- Options: each side's legal options at a simulator position come from the simulator's own
  request (`side_options`), so both sides only ever play legal choices.
- Evaluation: a simulated position is fed into a copy of the live poke-env battle (`after_turn`)
  and encoded exactly as in training; a finished battle scores 1 / 0.
- Our joint action is sampled from the solved mixed strategies, summed over worlds.
- Time: after a first pass, the rest of the time budget goes half to drawing more worlds and half
  to more seeds for the cells that decide each world's game, until the deadline.

Anything that fails falls back to sampling from the model alone, so the bot never times out.
"""

import copy
import itertools
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from poke_env.battle import DoubleBattle, Pokemon
from poke_env.battle.double_battle import _SHOWDOWN_TARGET_SLOTS
from poke_env.data import to_id_str

from checkpoint import LoadedModel
from embed_state import (
    ACTION_SPACE_SIZE,
    POKEDEX,
    STATS,
    BattleContext,
    current_pp,
    move_action_index,
    opponent_brought,
)
from live import battle_arrays_for, forget_inactive, match_nickname, track_line
from model_data import concat, to_torch
from simulator import SimPool, SimulatorError
from spreads import SpreadTable, heuristic_spread

log = logging.getLogger("destiny_knot.search")

# poke-env volatile effect -> (Showdown volatile id, full duration or None)
EFFECT_TO_VOLATILE = {
    "TAUNT": ("taunt", 3), "ENCORE": ("encore", 3), "CONFUSION": ("confusion", 4),
    "SUBSTITUTE": ("substitute", None), "LEECH_SEED": ("leechseed", None), "SALT_CURE": ("saltcure", None),
    "YAWN": ("yawn", 2), "FOCUS_ENERGY": ("focusenergy", None), "CHARGE": ("charge", None),
    "HEAL_BLOCK": ("healblock", 5), "THROAT_CHOP": ("throatchop", 2), "AQUA_RING": ("aquaring", None),
    "CURSE": ("curse", None), "MINIMIZE": ("minimize", None), "SMACK_DOWN": ("smackdown", None),
    "MAGNET_RISE": ("magnetrise", 5), "TORMENT": ("torment", None), "SYRUP_BOMB": ("syrupbomb", 4),
    "DRAGON_CHEER": ("dragoncheer", None), "IMPRISON": ("imprison", None), "DISABLE": ("disable", 5),
    "PERISH3": ("perishsong", 3), "PERISH2": ("perishsong", 2), "PERISH1": ("perishsong", 1),
}  # fmt: skip
SIDE_CONDITION_DURATIONS = {"tailwind": 4, "reflect": 5, "lightscreen": 5, "auroraveil": 5, "safeguard": 5, "mist": 5}
WEATHER_IDS = {"RAINDANCE": "raindance", "SUNNYDAY": "sunnyday", "SANDSTORM": "sandstorm", "SNOWSCAPE": "snowscape",
               "SNOW": "snowscape", "HAIL": "snowscape"}  # fmt: skip
STAT_NAMES = {"hp": "hp", "atk": "atk", "def": "def", "spa": "spa", "spd": "spd", "spe": "spe"}


@dataclass
class SearchConfig:
    time_budget: float = 30.0  # seconds per decision (most: play.py lowers it as Showdown's timer runs down)
    switch_budget: float = 10.0  # seconds for replacing a fainted Pokemon (most; at most time_budget)
    own_candidates: int = 8  # joint actions kept per side at each position
    opp_candidates: int = 8
    slot_a_candidates: int = 6  # slot-a options expanded when building joint actions
    worlds: int = 4  # worlds drawn for the first pass (more are drawn while time remains)
    seeds: int = 3  # random seeds per action pair per pass (more are added to the deciding cells while time remains)
    refine_threshold: float = 0.05  # options with at least this weight get more seeds ...
    refine_top: int = 3  # ... and so do each side's this many heaviest options
    solver_iterations: int = 2000  # regret-matching iterations
    progress_interval: float = 2.0  # seconds between progress snapshots (when choose() gets a callback)
    progress_solve_budget: float = 0.1  # most seconds per snapshot spent re-solving worlds whose tables changed
    opponent_spreads: str = "table"  # "table" (ladder spreads, spreads.py) or "formula" (heuristic_spread only)


# ---------------------------------------------------------------------------
# Hidden information
# ---------------------------------------------------------------------------


def sample_worlds(ctx: BattleContext, belief: np.ndarray, n: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """Samples which opponent team-sheet slots (1-6) were brought: revealed ones always, the rest
    drawn without replacement in proportion to the belief head's probabilities."""
    brought = opponent_brought(ctx)
    known = [s for s, b in brought.items() if b == "yes"]
    unknown = [s for s, b in brought.items() if b == "unknown"]
    need = max(0, min(4, len(ctx.opp_mons)) - len(known))
    if need == 0 or len(unknown) <= need:
        return [tuple(sorted(known + unknown[:need]))]
    worlds = set()
    for _ in range(n * 6):
        weights = np.array([max(belief[s - 1], 1e-3) for s in unknown], dtype=float)
        chosen, pool = [], list(unknown)
        for _ in range(need):
            p = weights / weights.sum()
            k = rng.choice(len(pool), p=p)
            chosen.append(pool.pop(k))
            weights = np.delete(weights, k)
        worlds.add(tuple(sorted(known + chosen)))
        if len(worlds) >= n:
            break
    return sorted(worlds)


# ---------------------------------------------------------------------------
# Building a simulator position from the live battle
# ---------------------------------------------------------------------------


def _showdown_set(name: str, species: str, item, ability, moves, nature, gender, evs: dict) -> dict:
    return {
        "name": name, "species": species, "item": item or "", "ability": ability or "", "moves": list(moves),
        "nature": nature or "serious", "gender": gender or "", "level": 50,
        "evs": {STAT_NAMES[s]: int(evs.get(s, 0)) for s in STATS}, "ivs": {s: 31 for s in STATS},
    }  # fmt: skip


def _mon_spec(mon: Pokemon, sheet_moves: list[str], ctx: BattleContext, own: bool) -> dict:
    status = mon.status.name.lower() if mon.status else None
    volatiles = []
    for effect, count in mon.effects.items():
        mapped = EFFECT_TO_VOLATILE.get(effect.name)
        if mapped is None:
            continue
        vid, full = mapped
        entry = {"id": vid}
        if full:
            entry["duration"] = max(1, full - (count if vid != "perishsong" else 0))
        if vid == "disable" and ctx.disabled_move.get(id(mon)):
            entry["move"] = ctx.disabled_move[id(mon)]
        if vid == "encore" and ctx.last_move.get(id(mon)):
            entry["move"] = ctx.last_move[id(mon)]
        volatiles.append(entry)
    spec = {
        "fainted": mon.fainted,
        "status": status if status != "fnt" else None,
        "status_counter": mon.status_counter,
        "sleep_turns_left": max(1, 2 - mon.status_counter),
        "boosts": dict(mon.boosts),
        "item": mon.item or "",
        # After a Mega Evolution the simulator sets the Mega's ability itself (poke-env can get it wrong,
        # e.g. Garchomp-Mega-Z as Garchomp-Mega); only an ability changed since (Skill Swap...) is passed
        "ability": to_id_str(getattr(mon, "temporary_ability", None) or ("" if id(mon) in ctx.mega_evolved else mon.ability) or ""),
        "pp": [current_pp(mon.moves[m]) if m in mon.moves else None for m in sheet_moves],
        "first_turn": mon.first_turn,
        # (an opponent's Mega Evolution keeps poke-env's base species name: the tracker records it)
        "mega": id(mon) in ctx.mega_evolved
        or ("mega" in to_id_str(mon.species) and to_id_str(mon.species) != to_id_str(mon.base_species)),
        "fallen": ctx.fallen_at_entry.get(id(mon), 0),
        "times_attacked": ctx.times_hit.get(id(mon), 0),
        "volatiles": volatiles,
        "protect_counter": mon.protect_counter,
        "last_move": ctx.last_move.get(id(mon)),
    }
    if own and mon.max_hp and mon.max_hp != 100:
        spec["hp_exact"] = mon.current_hp
    else:
        spec["hp_percent"] = round(mon.current_hp_fraction * 100)
    return spec


def _order(actives: list, mons: list[Pokemon], brought_slots: list[int]) -> list[int]:
    """Team-sheet slots in simulator team order: slot a and slot b first (a fainted Pokemon fills
    an empty active slot), then the rest of the brought Pokemon."""
    order = []
    fainted = [s for s in brought_slots if mons[s - 1].fainted]
    for mon in actives:
        if mon is not None:
            order.append(mons.index(mon) + 1)
        elif fainted:
            order.append(fainted.pop())
    order += [s for s in brought_slots if s not in order]
    return order


@dataclass
class World:
    spec: dict
    own_order: list[int]  # simulator team position (index + 1) -> team-sheet slot
    opp_order: list[int]


def build_world(battle: DoubleBattle, ctx: BattleContext, team_sets: list, opp_brought: tuple[int, ...], fmt: str,
                request: str | None = None, opp_spreads: dict[int, dict] | None = None) -> World:  # fmt: skip
    """A simulator battle spec for one world. `request="switch"` asks for end-of-turn replacements
    (every fainted active Pokemon with a healthy teammate on the bench) instead of moves.
    `opp_spreads` maps opponent team-sheet slots to Stat Points (default: `heuristic_spread`)."""
    pov, opp = battle.player_role, battle.opponent_role
    own_brought = [s for s, b in ctx.own_brought.items() if b == "yes"]
    own_order = _order(battle.active_pokemon, ctx.own_mons, own_brought)
    opp_order = _order(battle.opponent_active_pokemon, ctx.opp_mons, list(opp_brought))

    own_team, own_specs = [], []
    for slot in own_order:
        mon = ctx.own_mons[slot - 1]
        tb = next((t for t in team_sets if mon.identifies_as(t.species or t.nickname or "")), None)
        if tb is None:
            raise ValueError(f"no team-file set for {mon.species}")
        evs = dict(zip(STATS, tb.evs)) if tb.evs else {}
        own_team.append(_showdown_set(mon.name, tb.species or tb.nickname, tb.item, tb.ability, tb.moves, tb.nature, tb.gender, evs))
        own_specs.append(_mon_spec(mon, ctx.sheet_moves(mon, own=True), ctx, own=True))
    opp_team, opp_specs = [], []
    for slot in opp_order:
        mon, sheet = ctx.opp_mons[slot - 1], ctx.opp_sheet[slot - 1]
        species = POKEDEX[sheet["species"]]["name"]
        moves = [m["id"] for m in sheet["moves"]]
        opp_team.append(_showdown_set(mon.name, species, sheet["item"], sheet["ability"], moves, sheet["nature"],
                                      {"male": "M", "female": "F"}.get(sheet["gender"] or "", ""),
                                      (opp_spreads or {}).get(slot) or heuristic_spread(sheet)))  # fmt: skip
        opp_specs.append(_mon_spec(mon, moves, ctx, own=False))

    def side_conditions(conditions: dict) -> list[dict]:
        out = []
        for cond, value in conditions.items():
            cid = to_id_str(cond.name)
            if cid in ("spikes", "toxicspikes"):
                out.append({"id": cid, "layers": value})
            else:
                full = SIDE_CONDITION_DURATIONS.get(cid)
                out.append({"id": cid, **({"duration": max(1, full - (battle.turn - value))} if full else {})})
        return out

    field: dict = {"pseudo_weather": []}
    for weather, start in battle.weather.items():
        if weather.name in WEATHER_IDS:
            field["weather"] = {"id": WEATHER_IDS[weather.name], "duration": max(1, 5 - (battle.turn - start))}
    for f, start in battle.fields.items():
        entry = {"id": to_id_str(f.name), "duration": max(1, 5 - (battle.turn - start))}
        if f.is_terrain:
            field["terrain"] = entry
        else:
            field["pseudo_weather"].append(entry)

    names = {pov: "self", opp: "opponent"}
    spec = {
        "format": fmt,
        "turn": battle.turn,
        "request": request,
        "field": field,
        "sides": {
            pov: {"name": names[pov], "team": own_team, "mons": own_specs, "mega_used": battle.used_mega_evolve,
                  "conditions": side_conditions(battle.side_conditions)},
            opp: {"name": names[opp], "team": opp_team, "mons": opp_specs, "mega_used": battle.opponent_used_mega_evolve,
                  "conditions": side_conditions(battle.opponent_side_conditions)},
        },
    }  # fmt: skip
    return World(spec, own_order, opp_order)




# ---------------------------------------------------------------------------
# Options from simulator requests
# ---------------------------------------------------------------------------

PASS_ONLY = [1] + [0] * (ACTION_SPACE_SIZE - 1)
Options = list[dict[int, str]] | None  # per active slot: option index -> Showdown choice; None = nothing to choose


def _target_slots(target: str) -> list[str]:
    """Showdown move target ('adjacentAllyOrSelf') -> poke-env's target slots (['ally', 'self'])."""
    return _SHOWDOWN_TARGET_SLOTS.get(re.sub(r"(?<!^)(?=[A-Z])", "_", target).upper(), ["empty"])


class SideTools:
    """Maps a side's simulator Pokemon to team-sheet slots (by name: worlds are built with the
    live battle's names) and sheet slots to their move lists."""

    def __init__(self, ctx: BattleContext, own: bool):
        mons, sheets = (ctx.own_mons, ctx.own_sheet) if own else (ctx.opp_mons, ctx.opp_sheet)
        self.by_name = {m.name: s for s, m in enumerate(mons, start=1)}
        self.moves = {s: [m["id"] for m in sheet["moves"]] for s, sheet in enumerate(sheets, start=1)}

    def slot(self, entry: dict) -> int | None:
        return self.by_name.get(entry["ident"].split(": ", 1)[1])


def side_options(request: dict | None, tools: SideTools, own_alive: list[bool], foe_alive: list[bool]) -> Options:
    """Exact options for one side from the simulator's request (`wait` -> None). Moves keep their
    team-sheet slot in the option index but are chosen by their position in the request; Struggle
    and Recharge, which have no option of their own, are put on option 0."""
    if not request or request.get("wait") or request.get("teamPreview"):
        return None
    mons = request["side"]["pokemon"]
    slots = [tools.slot(m) for m in mons]
    fainted = [m["condition"].endswith("fnt") for m in mons]
    bench = {slots[k]: f"switch {k + 1}" for k in range(2, len(mons)) if not fainted[k] and slots[k]}
    out: list[dict[int, str]] = []
    if "forceSwitch" in request:
        forced = request["forceSwitch"]
        for pos in (0, 1):
            opts: dict[int, str] = {}
            if pos < len(forced) and forced[pos]:
                opts = dict(bench)
                if len(bench) < sum(1 for f in forced if f):
                    opts[0] = "pass"
            out.append(opts or {0: "pass"})
        return out
    actives = request.get("active") or []
    for pos in (0, 1):
        opts = {}
        active = actives[pos] if pos < len(actives) else None
        if active is not None and pos < len(mons) and not fainted[pos] and slots[pos]:
            sheet = tools.moves[slots[pos]]
            relative = {"self": -1 - pos, "ally": -2 + pos, "opp1": 1, "opp2": 2, "empty": 0}
            mega = bool(active.get("canMegaEvo"))
            for k, move in enumerate(active.get("moves", [])):
                if move.get("disabled"):
                    continue
                if move["id"] not in sheet:
                    opts.setdefault(0, f"move {k + 1}")
                    continue
                for t in sorted({relative[s] for s in _target_slots(move.get("target", "normal"))}):
                    if (t < 0 and not own_alive[-t - 1]) or (t > 0 and not foe_alive[t - 1]):
                        continue
                    choice = f"move {k + 1}" + (f" {t}" if t else "")
                    opts[move_action_index(sheet.index(move["id"]), t, False)] = choice
                    if mega:
                        opts[move_action_index(sheet.index(move["id"]), t, True)] = choice + " mega"
            if not active.get("trapped"):
                opts.update(bench)
        out.append(opts or {0: "pass"})
    return out


def _masks(options: Options) -> list[list[int]]:
    if options is None:
        return [PASS_ONLY, PASS_ONLY]
    return [[1 if i in opts else 0 for i in range(ACTION_SPACE_SIZE)] for opts in options]


def _slot_b_mask(options: Options, a: int) -> list[int]:
    """Slot b's options once slot a chose `a`: not the same switch-in, not a second Mega Evolution,
    and not a second pass when both slots must be replaced and a Pokemon is left to send in."""
    mask = list(_masks(options)[1])
    if 1 <= a <= 6:
        mask[a] = 0
    if a >= 27:
        mask[27:] = [0] * 20
    if a == 0 and options is not None and options[1].get(0) == "pass" and any(mask[1:7]):
        mask[0] = 0
    if sum(mask) == 0:
        mask[0] = 1
    return mask


def _joint_choice(options: Options, joint: tuple[int, int]) -> str | None:
    if options is None:
        return None
    return ", ".join(options[pos].get(i, "pass") for pos, i in enumerate(joint))


def decision_type_of(kinds: dict, pov: str, opp: str) -> str:
    """Decision type of a simulator position from both sides' request kinds (move / switch / wait)."""
    if kinds.get(pov) == "switch":
        return "force_switch"
    if kinds.get(opp) == "switch":
        return "opponent_force_switch"
    return "turn"


def can_search(battle: DoubleBattle, forced: list) -> bool:
    """Start-of-turn decisions and end-of-turn replacements (every slot asked to switch holds a
    fainted Pokemon) are searched; mid-turn switches (U-turn, Eject Button) and decisions with a
    move outside the option space (Recharge, Struggle) are not."""
    if any(f is not None for f in forced):
        return False
    if not any(battle.force_switch):
        return True
    return all(mon is None or mon.fainted for mon, f in zip(battle.active_pokemon, battle.force_switch) if f)


# ---------------------------------------------------------------------------
# Evaluating positions with the battle network (batched)
# ---------------------------------------------------------------------------


@dataclass
class Position:
    battle: DoubleBattle  # poke-env view of the position (a copy of the live battle)
    ctx: BattleContext
    decision_type: str
    own: Options
    opp: Options
    policy: bool = True  # False: only the value is needed


Candidate = tuple[tuple[int, int], float, str | None]  # joint option indices, prior, Showdown choice


@dataclass
class Evaluation:
    value: float  # P(we win)
    own: list[Candidate]
    opp: list[Candidate]


def _softmax(logits: torch.Tensor) -> np.ndarray:
    x = logits.detach().double().numpy()
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


class Evaluator:
    """Value and top joint actions for both sides at many positions, in two network passes: one
    for the value and slot a's policy, one for slot b conditioned on each side's top slot-a options."""

    def __init__(self, model: LoadedModel, cfg: "SearchConfig", ratings: dict, value_fn=None):
        self.model, self.cfg, self.ratings, self.value_fn = model, cfg, ratings, value_fn

    def __call__(self, positions: list[Position]) -> list[Evaluation]:
        if not positions:
            return []
        net = self.model.battle
        rows = [battle_arrays_for(self.model, p.battle, p.ctx, self.ratings, _masks(p.own), p.decision_type, _masks(p.opp))
                for p in positions]  # fmt: skip
        batch = to_torch(concat(rows))
        with torch.no_grad():
            encoded = net.encode(batch)
            first = net(batch, encoded=encoded)
        if self.value_fn is not None:
            values = [float(self.value_fn(p.battle, p.ctx)) for p in positions]
        else:
            values = torch.sigmoid(first["value"]).tolist()

        # Second pass: one row per top slot-a option (own and opponent overrides share rows)
        sides = (("", "own", self.cfg.own_candidates), ("opp_", "opp", self.cfg.opp_candidates))
        index, override, legal_b, plans = [], {"": [], "opp_": []}, {"": [], "opp_": []}, []
        for n, p in enumerate(positions):
            if not p.policy:
                plans.append(None)
                continue
            tops, probs_a = {}, {}
            for prefix, attr, _ in sides:
                options = getattr(p, attr)
                probs_a[prefix] = _softmax(first[f"{prefix}policy"][n, 0])
                if options is None:
                    tops[prefix] = []
                else:
                    order = np.argsort(-probs_a[prefix])
                    tops[prefix] = [int(i) for i in order if int(i) in options[0]][: self.cfg.slot_a_candidates]
            start = len(index)
            for r in range(max(1, *(len(t) for t in tops.values()))):
                index.append(n)
                for prefix, attr, _ in sides:
                    top = tops[prefix]
                    a = top[min(r, len(top) - 1)] if top else 0
                    override[prefix].append(a)
                    legal_b[prefix].append(_slot_b_mask(getattr(p, attr), a) if top else PASS_ONLY)
            plans.append((start, tops, probs_a))
        second = None
        if index:
            rows_b = {key: value[torch.tensor(index)] for key, value in batch.items()}  # (inputs the heads read)
            for prefix in ("", "opp_"):
                rows_b[f"{prefix}legal"] = torch.stack(
                    [rows_b[f"{prefix}legal"][:, 0], torch.tensor(legal_b[prefix], dtype=torch.bool)], dim=1
                )
            rows = torch.tensor(index)
            with torch.no_grad():
                second = net(rows_b, partner_override={k: torch.tensor(v) for k, v in override.items()},
                             encoded=tuple(x[rows] for x in encoded))  # fmt: skip

        out = []
        for n, p in enumerate(positions):
            plan = plans[n]
            cands = {}
            for prefix, attr, k in sides:
                options = getattr(p, attr)
                if options is None:
                    cands[attr] = [((0, 0), 1.0, None)]
                    continue
                if plan is None:
                    cands[attr] = []
                    continue
                start, tops, probs_a = plan
                joints = []
                for r, a in enumerate(tops[prefix]):
                    mask_b = legal_b[prefix][start + r]
                    p_b = _softmax(second[f"{prefix}policy"][start + r, 1])
                    for b in np.argsort(-p_b)[:k]:
                        if mask_b[b]:
                            joints.append(((a, int(b)), float(probs_a[prefix][a] * p_b[b])))
                joints.sort(key=lambda x: -x[1])
                joints = joints[:k]
                total = sum(prior for _, prior in joints) or 1.0
                cands[attr] = [(joint, prior / total, _joint_choice(options, joint)) for joint, prior in joints]
            out.append(Evaluation(values[n], cands["own"], cands["opp"]))
        return out


# ---------------------------------------------------------------------------
# Applying simulated turns to a copy of the live battle
# ---------------------------------------------------------------------------

_SKIP_LINES = {"", "t:", "j", "l", "inactive", "split", "gametype", "player", "teamsize", "gen", "tier", "rule",
               "start", "win", "tie", "debug", "html", "raw"}  # fmt: skip


def after_turn(battle: DoubleBattle, ctx: BattleContext, lines: list[str]) -> tuple[DoubleBattle, BattleContext]:
    """The position after simulated protocol lines: the simulator's view (from our side) is fed
    into a copy of `battle`, so it is encoded exactly like a live position."""
    memo: dict = {}
    battle_copy = copy.deepcopy(battle, memo)
    # The context's team sheets never change, so they are shared; its Pokemon and trackers
    # (keyed by id(Pokemon)) are pointed at the copied Pokemon
    ctx_copy = copy.copy(ctx)
    ctx_copy.own_mons = [memo.get(id(m), m) for m in ctx.own_mons]
    ctx_copy.opp_mons = [memo.get(id(m), m) for m in ctx.opp_mons]
    ctx_copy.last_move = {id(memo[k]): v for k, v in ctx.last_move.items() if k in memo}
    ctx_copy.disabled_move = {id(memo[k]): v for k, v in ctx.disabled_move.items() if k in memo}
    ctx_copy.mega_evolved = {id(memo[k]) for k in ctx.mega_evolved if k in memo}
    ctx_copy.fainted = dict(ctx.fainted)
    ctx_copy.fallen_at_entry = {id(memo[k]): v for k, v in ctx.fallen_at_entry.items() if k in memo}
    ctx_copy.times_hit = {id(memo[k]): v for k, v in ctx.times_hit.items() if k in memo}
    matched: set[str] = set()
    for line in lines:
        parts = line.split("|")
        if len(parts) < 2 or parts[1] in _SKIP_LINES:
            continue
        try:
            if len(parts) > 3 and parts[1] in ("switch", "drag", "replace"):
                match_nickname(battle_copy, parts[2], parts[3], matched)
            battle_copy.parse_message(parts)
            track_line(battle_copy, ctx_copy, parts)
        except Exception:
            continue  # a message poke-env can't apply doesn't stop the evaluation
    forget_inactive(ctx_copy)
    return battle_copy, ctx_copy


def _outcome_value(result: dict) -> float:
    return 1.0 if result["winner"] == "self" else 0.0 if result["winner"] == "opponent" else 0.5


# ---------------------------------------------------------------------------
# Solving a payoff table
# ---------------------------------------------------------------------------


def hp_changes(before: DoubleBattle, after: DoubleBattle) -> tuple[list, list]:
    """Each side's Pokemon whose HP changed over a simulated turn, as [species, HP % before, HP %
    after] (0 after = fainted): ours, then theirs."""
    sides = []
    for team_before, team_after in ((before.team, after.team), (before.opponent_team, after.opponent_team)):
        changed = []
        for key, mon in team_before.items():
            new = team_after.get(key)
            if new is None:
                continue
            hp_before = round(100 * mon.current_hp_fraction)
            hp_after = 0 if new.fainted else round(100 * new.current_hp_fraction)
            if hp_before != hp_after:
                changed.append([POKEDEX.get(to_id_str(mon.species), {}).get("name", mon.species), hp_before, hp_after])
        sides.append(changed)
    return sides[0], sides[1]


def solve_matrix_both(payoff: np.ndarray, iterations: int) -> tuple[np.ndarray, np.ndarray]:
    """Both players' mixed strategies for a zero-sum matrix game (we maximize `payoff`, rows are
    ours), by regret matching for both players: the average strategies (ours, theirs)."""
    n, m = payoff.shape
    regret_row, regret_col = np.zeros(n), np.zeros(m)
    total_row, total_col = np.zeros(n), np.zeros(m)
    for _ in range(iterations):
        x = np.maximum(regret_row, 0)
        x = x / x.sum() if x.sum() > 0 else np.full(n, 1 / n)
        y = np.maximum(regret_col, 0)
        y = y / y.sum() if y.sum() > 0 else np.full(m, 1 / m)
        row_values = payoff @ y
        col_values = -(x @ payoff)
        regret_row += row_values - x @ row_values
        regret_col += col_values - y @ col_values
        total_row += x
        total_col += y
    return total_row / total_row.sum(), total_col / total_col.sum()


def solve_matrix(payoff: np.ndarray, iterations: int) -> np.ndarray:
    """Our mixed strategy (see `solve_matrix_both`)."""
    return solve_matrix_both(payoff, iterations)[0]


def important(strategy: np.ndarray, threshold: float, top: int) -> list[int]:
    """Indices worth refining: weight at least `threshold`, plus the `top` heaviest (so that a
    close runner-up can still overtake a pure strategy)."""
    order = [int(i) for i in np.argsort(-strategy)]
    return sorted(set(order[:top]) | {i for i in order if strategy[i] >= threshold})


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


@dataclass
class WorldState:
    """One distinct world and everything simulated in it so far."""

    brought: tuple[int, ...]
    spreads: dict[int, dict]
    world: World
    ev: Evaluation
    sums: np.ndarray  # [our candidates, their candidates] summed win probability
    counts: np.ndarray  # simulated turns per cell
    outcomes: dict  # (i, j) -> each simulated turn's [win probability, our HP changes, their HP changes]
    weight: int = 1  # how many of the drawn worlds were this one
    # The latest solution of its table: (simulations when solved, payoff, columns, our strategy, theirs).
    # Up to date while no simulation has been added since; otherwise kept for progress snapshots.
    solved: tuple | None = None

    def stale(self) -> bool:
        return self.solved is None or self.solved[0] != int(self.counts.sum())


class MatrixSearch:
    """One-turn search: every (our candidate, their candidate) pair is played for one turn with
    several random seeds in each world; each world's payoff table is solved and the strategies are
    averaged over the worlds, weighted by how often each was drawn.

    It uses all of its time: after a first pass (`cfg.worlds` worlds, `cfg.seeds` seeds per pair),
    it alternates, sharing the remaining time equally, between drawing more worlds and adding seeds
    to the cells that decide each world's game (our and their options with at least
    `cfg.refine_threshold` weight, or among the `cfg.refine_top` heaviest)."""

    def __init__(self, model: LoadedModel, pool: SimPool, team_sets: list, fmt: str, cfg: SearchConfig | None = None,
                 rng: np.random.Generator | None = None, value_fn=None):  # fmt: skip
        """`value_fn(battle, ctx) -> win probability` replaces the value head when given (for testing
        the search with a hand-written evaluation)."""
        self.model, self.pool, self.team_sets, self.format = model, pool, team_sets, fmt
        self.value_fn = value_fn
        self.cfg = cfg or SearchConfig()
        self.rng = rng or np.random.default_rng()
        self.executor = ThreadPoolExecutor(len(pool))
        self.counter = itertools.count()
        self.spreads = SpreadTable.load(fmt) if self.cfg.opponent_spreads == "table" else SpreadTable()
        # Work done per world after the search stops, measured as it runs: solving its table once more
        # (here) and anything the caller does per world before sending the choice (`finish_per_world`,
        # e.g. labelling the decision log). The search stops early enough to fit it before the deadline.
        self.solve_seconds = 0.02
        self.finish_per_world = 0.0

    def _seed(self) -> list[int]:
        return [int(x) for x in self.rng.integers(1, 2**16, 4)]

    def _draw(self, ctx: BattleContext, belief: np.ndarray) -> tuple[tuple[int, ...], dict[int, dict]]:
        """One world: the opponent's brought slots drawn from the belief head, and each one's Stat
        Points drawn from the spread table (the formula when there's no data)."""
        brought = sample_worlds(ctx, belief, 1, self.rng)[0]
        return brought, {s: self.spreads.sample(ctx.opp_sheet[s - 1], self.rng) for s in brought}

    @staticmethod
    def _key(brought, spreads) -> tuple:
        return brought, tuple((slot, tuple(spreads[slot][s] for s in STATS)) for slot in sorted(spreads))

    def _root(self, battle: DoubleBattle, ctx: BattleContext, reply: dict, live_masks, tools) -> Position:
        """The root position of a built world, with both sides' exact options from the simulator
        (ours restricted to what the live request allows)."""
        pov, opp = battle.player_role, battle.opponent_role
        own = side_options(reply["requests"][pov], tools[0], reply["actives"][pov], reply["actives"][opp])
        if own is None:
            raise SimulatorError("the simulator has no decision for us in this position")
        own = [{i: c for i, c in opts.items() if live_masks[pos][i]} for pos, opts in enumerate(own)]
        if not all(own):
            raise SimulatorError("the simulator's options don't match the live request")
        theirs = side_options(reply["requests"][opp], tools[1], reply["actives"][opp], reply["actives"][pov])
        decision_type = "force_switch" if any(battle.force_switch) else "turn"
        return Position(battle, ctx, decision_type, own, theirs)

    def _open(self, battle, ctx, draws, live_masks, tools, evaluator) -> list[WorldState]:
        """Builds the given worlds in the simulator and evaluates their roots (in parallel)."""
        request = "switch" if any(battle.force_switch) else None
        worlds = [build_world(battle, ctx, self.team_sets, b, self.format, request, sp) for b, sp in draws]
        sid = next(self.counter)

        def build(k: int):
            worker = self.pool.worker(k)
            try:
                return worker.call("build", key=f"r{sid}", spec=worlds[k].spec)
            finally:
                worker.call("drop", key=f"r{sid}")

        replies = list(self.executor.map(build, range(len(worlds))))
        roots = [self._root(battle, ctx, reply, live_masks, tools) for reply in replies]
        evals = evaluator(roots)
        return [WorldState(b, sp, w, ev, np.zeros((len(ev.own), len(ev.opp))), np.zeros((len(ev.own), len(ev.opp))), {})
                for (b, sp), w, ev in zip(draws, worlds, evals)]  # fmt: skip

    def close(self):
        self.executor.shutdown(wait=False)

    def _solve(self, st: WorldState):
        """(payoff, columns, our strategy, theirs) for the world's current table, solved once per
        change of the table (solving is deterministic), or None if nothing was simulated yet."""
        if not st.stale():
            return st.solved[1:]
        table = self._table(st)
        if table is None:
            return None
        payoff, columns = table
        t0 = time.time()
        ours, theirs = solve_matrix_both(payoff, self.cfg.solver_iterations)
        self.solve_seconds = 0.9 * self.solve_seconds + 0.1 * (time.time() - t0)
        st.solved = (int(st.counts.sum()), payoff, columns, ours, theirs)
        return st.solved[1:]

    def _snapshot(self, states: list[WorldState], started: float, planned: float, worlds_drawn: int,
                  simulations: int) -> dict:  # fmt: skip
        """The search so far: the current mix over our joint actions (each world's latest solution,
        averaged by weight; the heaviest worlds whose tables changed are re-solved first, within
        `cfg.progress_solve_budget`), and the effort."""
        t0 = time.time()
        for st in sorted(states, key=lambda s: -s.weight):
            if time.time() - t0 > self.cfg.progress_solve_budget:
                break
            if st.stale():
                self._solve(st)
        mass: dict[tuple[int, int], float] = {}
        values: dict[tuple[int, int], list[tuple[float, float]]] = {}
        total = 0
        for st in states:
            if st.solved is None:
                continue
            _, payoff, _, ours, _ = st.solved
            for i, (joint, _, _) in enumerate(st.ev.own):
                mass[joint] = mass.get(joint, 0.0) + st.weight * float(ours[i])
                values.setdefault(joint, []).append((st.weight, float(payoff[i].mean())))
            total += st.weight
        ranked = sorted(mass, key=lambda j: -mass[j])
        mix = [[list(j), round(mass[j] / total, 4), round(sum(w * v for w, v in values[j]) / sum(w for w, _ in values[j]), 6)]
               for j in ranked]  # fmt: skip
        return {"elapsed": round(time.time() - started, 1), "planned": round(planned, 1), "worlds": len(states),
                "worlds_drawn": worlds_drawn, "simulations": simulations, "mix": mix}  # fmt: skip

    def choose(self, battle: DoubleBattle, ctx: BattleContext, batch: dict, ratings: dict, live_masks,
               deadline=None, progress=None) -> tuple[tuple[int, int], dict]:  # fmt: skip
        """Our joint action (option index per slot) and a summary for logging. `deadline()` gives
        the time (time.time()) to finish by, and may change while searching (e.g. when Showdown's
        timer message arrives); default `cfg.time_budget` seconds from now. The summary's "detail"
        holds everything the search looked at, for the decision log: per distinct world its weight,
        the opponent's assumed back line and Stat Points, both sides' candidates with their priors,
        the payoff table, our solved strategy and every simulated turn; and the final mix.

        `progress(snapshot)`, when given, is called about every `cfg.progress_interval` seconds while
        searching with the mix so far (see `_snapshot`)."""
        started = time.time()
        if deadline is None:
            fixed = started + self.cfg.time_budget
            deadline = lambda: fixed  # noqa: E731
        outer_deadline = deadline
        states: list[WorldState] = []

        def deadline() -> float:  # the outer deadline, less the work per world still to come after searching
            stale = sum(1 for st in states if st.stale())  # the others' solutions are reused
            return outer_deadline() - 0.2 - 1.2 * (stale * self.solve_seconds + len(states) * self.finish_per_world)

        simulations, worlds_drawn = 0, self.cfg.worlds
        next_report = started + self.cfg.progress_interval

        def report(force: bool = False):
            nonlocal next_report
            if progress is None or (not force and time.time() < next_report):
                return
            next_report = time.time() + self.cfg.progress_interval
            try:
                progress(self._snapshot(states, started, outer_deadline() - started, worlds_drawn, simulations))
            except Exception:
                pass  # reporting never affects the search
        evaluator = Evaluator(self.model, self.cfg, ratings, self.value_fn)
        tools = (SideTools(ctx, own=True), SideTools(ctx, own=False))
        with torch.no_grad():
            belief = torch.sigmoid(self.model.battle(batch)["belief"][0]).numpy()

        # First pass: cfg.worlds drawn worlds (repeats count as extra weight)
        draws, drawn = [], {}
        for _ in range(self.cfg.worlds):
            b, sp = self._draw(ctx, belief)
            key = self._key(b, sp)
            if key not in drawn:
                draws.append((b, sp))
            drawn[key] = drawn.get(key, 0) + 1
        states = self._open(battle, ctx, draws, live_masks, tools, evaluator)
        index: dict[tuple, WorldState] = {}
        for st in states:
            key = self._key(st.brought, st.spreads)
            st.weight = drawn[key]
            index[key] = st
        if all(len(st.ev.own) <= 1 for st in states):
            joint = states[0].ev.own[0][0]
            return joint, {"reason": "single candidate", "detail": {"worlds": [], "mix": [[list(joint), 1.0, None]]}}

        per_sim = None  # seconds per simulated turn, measured
        searched = []
        report(force=True)
        for st in states:
            report()
            if time.time() > deadline() and searched:
                break
            t0 = time.time()
            n = self._simulate(battle, ctx, st, self._all_cells(st), self.cfg.seeds, evaluator, deadline())
            if n:
                per_sim = (time.time() - t0) / n
                simulations += n
                searched.append(st)
        states = searched

        # Then: more worlds and more seeds, half the remaining time each, until the deadline
        spent = {"worlds": 0.0, "seeds": 0.0}
        rounds = {"worlds": 0, "seeds": 0}
        repeats_in_a_row, failures, worlds_left, turn = 0, 0, True, 0
        while states and per_sim is not None:
            report()
            order = ["worlds", "seeds"] if worlds_left and spent["worlds"] <= spent["seeds"] else ["seeds", "worlds"]
            did = False
            for kind in order:
                if kind == "worlds" and worlds_left:
                    cost = per_sim * len(states[0].ev.own) * len(states[0].ev.opp) * self.cfg.seeds + 0.3
                    if deadline() - time.time() < cost * 1.2:
                        continue
                    t0 = time.time()
                    b, sp = self._draw(ctx, belief)
                    worlds_drawn += 1
                    key = self._key(b, sp)
                    if key in index:  # drawn before: it just counts for more
                        index[key].weight += 1
                        repeats_in_a_row += 1
                        worlds_left = repeats_in_a_row < 20  # every likely world has been drawn
                        did = True
                        break
                    repeats_in_a_row = 0
                    try:
                        st = self._open(battle, ctx, [(b, sp)], live_masks, tools, evaluator)[0]
                    except SimulatorError:
                        failures += 1
                        worlds_left = failures < 3
                        continue
                    n = self._simulate(battle, ctx, st, self._all_cells(st), self.cfg.seeds, evaluator, deadline())
                    index[key] = st
                    if n:
                        states.append(st)
                        simulations += n
                    spent["worlds"] += time.time() - t0
                    rounds["worlds"] += 1
                    did = True
                    break
                if kind == "seeds":
                    st = sorted(states, key=lambda s: -s.weight)[turn % len(states)]
                    cells = self._important_cells(st)
                    if not cells or deadline() - time.time() < (per_sim * len(cells) * self.cfg.seeds + 0.1) * 1.2:
                        continue
                    t0 = time.time()
                    simulations += self._simulate(battle, ctx, st, cells, self.cfg.seeds, evaluator, deadline())
                    spent["seeds"] += time.time() - t0
                    rounds["seeds"] += 1
                    turn += 1
                    did = True
                    break
            if not did:
                break

        # Final strategies, averaged over the distinct worlds by weight
        mass: dict[tuple[int, int], float] = {}
        values: dict[tuple[int, int], list[tuple[float, float]]] = {}
        world_details, total_weight = [], 0
        for st in sorted(states, key=lambda s: -s.weight):
            solution = self._solve(st)
            if solution is None:
                continue
            payoff, columns, strategy, _ = solution
            world_details.append({
                "weight": st.weight,
                "value": round(float(st.ev.value), 6),
                "opp_brought": list(st.brought),
                "opp_spreads": {slot: [spread[s] for s in STATS] for slot, spread in st.spreads.items()},
                "own": [[list(joint), round(prior, 4)] for joint, prior, _ in st.ev.own],
                "opp": [[list(st.ev.opp[j][0]), round(st.ev.opp[j][1], 4)] for j in columns],
                "payoff": np.round(payoff, 6).tolist(),
                "strategy": np.round(strategy, 4).tolist(),
                "outcomes": [[st.outcomes.get((i, j), []) for j in columns] for i in range(len(st.ev.own))],
            })  # fmt: skip
            for i, (joint, _, _) in enumerate(st.ev.own):
                mass[joint] = mass.get(joint, 0.0) + st.weight * float(strategy[i])
                values.setdefault(joint, []).append((st.weight, float(payoff[i].mean())))
            total_weight += st.weight
        if not mass:
            raise SimulatorError("no world could be searched")
        joints = list(mass)
        p = np.array([mass[j] for j in joints])
        pick = joints[int(self.rng.choice(len(joints), p=p / p.sum()))]
        ranked = sorted(joints, key=lambda j: -mass[j])
        mean_value = {j: sum(w * v for w, v in values[j]) / sum(w for w, _ in values[j]) for j in joints}
        summary = {
            "worlds": len(world_details),
            "worlds_drawn": worlds_drawn,
            "simulations": simulations,
            "rounds": rounds,
            "seconds": round(time.time() - started, 2),
            "top": [(j, round(mass[j] / total_weight, 3), round(mean_value[j], 3)) for j in ranked[:4]],
            "detail": {
                "worlds": world_details,
                "mix": [[list(j), round(mass[j] / total_weight, 4), round(mean_value[j], 6)] for j in ranked],
            },
        }  # fmt: skip
        return pick, summary

    @staticmethod
    def _all_cells(st: WorldState) -> list[tuple[int, int]]:
        return [(i, j) for i in range(len(st.ev.own)) for j in range(len(st.ev.opp))]

    def _important_cells(self, st: WorldState) -> list[tuple[int, int]]:
        """The cells that decide this world's game: our and their options that the current solution
        plays (or that are close behind)."""
        solution = self._solve(st)
        if solution is None:
            return []
        _, columns, ours, theirs = solution
        rows = important(ours, self.cfg.refine_threshold, self.cfg.refine_top)
        cols = [columns[j] for j in important(theirs, self.cfg.refine_threshold, self.cfg.refine_top)]
        return [(i, j) for i in rows for j in cols]

    @staticmethod
    def _table(st: WorldState):
        """Payoff table [our candidates, their candidates] of mean win probability, and the indices
        of their candidates kept (those the simulator rejected in this world are dropped)."""
        seen = st.counts > 0
        valid_cols = [j for j in range(st.counts.shape[1]) if seen[:, j].all()]
        if not valid_cols:
            return None
        values = np.where(seen, st.sums / np.maximum(st.counts, 1), 0.5)
        return values[:, valid_cols], valid_cols

    def _simulate(self, battle, ctx, st: WorldState, cells: list[tuple[int, int]], n_seeds: int, evaluator: Evaluator,
                  deadline: float) -> int:  # fmt: skip
        """Plays each cell's pair of joint actions for one turn with `n_seeds` fresh seeds (the same
        seeds for every cell, so cells are compared under the same luck) and adds the results to the
        world's table. Returns the number of simulated turns that counted."""
        pov, opp = battle.player_role, battle.opponent_role
        pairs = []
        for i, j in cells:
            choices = {pov: st.ev.own[i][2], opp: st.ev.opp[j][2]}
            pairs.append((i, j, {role: c for role, c in choices.items() if c is not None}))
        if not pairs:
            return 0
        seeds = [self._seed() for _ in range(n_seeds)]
        chunks = [pairs[k :: len(self.pool)] for k in range(len(self.pool))]
        key = f"w{next(self.counter)}"

        def run(worker_index: int, chunk):
            if not chunk:
                return []
            worker = self.pool.worker(worker_index)
            worker.call("build", key=key, spec=st.world.spec)
            try:
                reply = worker.call("step", key=key, pov=pov, choices=[c for _, _, c in chunk], seeds=seeds)
            finally:
                worker.call("drop", key=key)
            return [(i, j, reply["results"][n * len(seeds) + s]) for n, (i, j, _) in enumerate(chunk) for s in range(len(seeds))]

        futures = [self.executor.submit(run, w, chunk) for w, chunk in enumerate(chunks)]
        results = [r for f in futures for r in f.result(timeout=max(1.0, deadline - time.time() + 5))]

        positions, pending = [], []
        counted = 0
        for i, j, result in results:
            if result.get("crashed"):
                log.debug("simulator crashed: %s [%s]\n%s", result["error"], result.get("state"), "\n".join(result.get("tail", [])))
            if result.get("error"):
                continue
            battle_after, ctx_after = after_turn(battle, ctx, result["log"])
            changes = hp_changes(battle, battle_after)
            if result["ended"]:
                value = _outcome_value(result)
                st.sums[i, j] += value
                st.counts[i, j] += 1
                st.outcomes.setdefault((i, j), []).append([round(float(value), 6), *changes])
                counted += 1
                continue
            decision_type = decision_type_of(result["kinds"], pov, opp)
            positions.append(Position(battle_after, ctx_after, decision_type, None, None, policy=False))
            pending.append((i, j, changes))
        for (i, j, changes), e in zip(pending, evaluator(positions)):
            st.sums[i, j] += e.value
            st.counts[i, j] += 1
            st.outcomes.setdefault((i, j), []).append([round(float(e.value), 6), *changes])
            counted += 1
        return counted
