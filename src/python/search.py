"""
Search for Destiny Knot (stage 1: one-turn matrix search). See MODELS.md "Search".

For a start-of-turn decision:
1. Candidates: the top joint actions (slot a, slot b) for each side from the battle network's policy
   heads (slot b conditioned on slot a), restricted to legal options.
2. Worlds: the opponent's unrevealed back Pokemon are sampled from the belief head; their hidden
   Stat Points use a heuristic spread (`heuristic_spread`). Each world is built in Pokemon Showdown's
   simulator (sim_worker.js) from the observed state.
3. Every (our candidate, their candidate) pair is played for one turn with several random seeds.
   Each resulting position is fed into a copy of the live poke-env battle and scored by the value
   head (a finished battle scores 1 or 0), so positions are encoded exactly as in training.
4. Each world's payoff table is solved for a mixed strategy (regret matching); strategies are
   averaged over worlds and our joint action is sampled from the result.

Anything that fails falls back to sampling from the model alone, so the bot never times out.
"""

import copy
import itertools
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from poke_env.battle import DoubleBattle, Pokemon
from poke_env.data import to_id_str

from checkpoint import LoadedModel
from embed_state import POKEDEX, STATS, BattleContext, current_pp, nature_multipliers, opponent_brought
from live import battle_arrays_for, forget_inactive, match_nickname, track_line
from model_data import OPTION_MEGA, OPTION_MOVE_SLOT, OPTION_TARGET, concat, to_torch
from simulator import SimPool, SimulatorError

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
    time_budget: float = 10.0  # seconds per decision
    own_candidates: int = 8  # joint actions kept per side
    opp_candidates: int = 8
    slot_a_candidates: int = 6  # slot-a options expanded when building joint actions
    worlds: int = 4  # samples of the opponent's unrevealed Pokemon
    seeds: int = 3  # random seeds (damage rolls, crits, accuracy) per action pair
    solver_iterations: int = 2000


# ---------------------------------------------------------------------------
# Hidden information
# ---------------------------------------------------------------------------


def heuristic_spread(sheet: dict) -> dict[str, int]:
    """Assumed Stat Points for an opponent Pokemon (66 total, max 32 per stat): 32 in the stat its
    nature raises (the higher attacking stat for a neutral nature), 32 in Speed if it is reasonably
    fast (base 80+) and Speed isn't already maxed, otherwise in HP; the last 2 in HP (or Defense)."""
    base, mult = sheet["base_stats"], sheet["nature_multipliers"]
    raised = [s for s in STATS[1:] if mult.get(s, 1) > 1]
    plus = raised[0] if raised else ("atk" if base["atk"] >= base["spa"] else "spa")
    second = "spe" if plus != "spe" and base["spe"] >= 80 else "hp"
    spread = {s: 0 for s in STATS}
    spread[plus] += 32
    spread[second] = min(32, spread[second] + 32)
    spread["hp" if spread["hp"] < 32 else "def"] += 2
    return spread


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
        "ability": to_id_str(getattr(mon, "temporary_ability", None) or mon.ability or ""),
        "pp": [current_pp(mon.moves[m]) if m in mon.moves else None for m in sheet_moves],
        "first_turn": mon.first_turn,
        "mega": "mega" in to_id_str(mon.species) and to_id_str(mon.species) != to_id_str(mon.base_species),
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


def build_world(battle: DoubleBattle, ctx: BattleContext, team_sets: list, opp_brought: tuple[int, ...], fmt: str) -> World:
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
                                      {"male": "M", "female": "F"}.get(sheet["gender"] or "", ""), heuristic_spread(sheet)))  # fmt: skip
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
# Actions
# ---------------------------------------------------------------------------


def _slot_choice(index: int, order: list[int]) -> str | None:
    """Option index -> Showdown choice for one active slot (None if impossible in this world)."""
    if index == 0:
        return "pass"
    if index <= 6:
        return f"switch {order.index(index) + 1}" if index in order else None
    target = int(OPTION_TARGET[index])
    choice = f"move {int(OPTION_MOVE_SLOT[index]) + 1}"
    if target:
        choice += f" {target}"
    if OPTION_MEGA[index]:
        choice += " mega"
    return choice


def joint_choice(joint: tuple[int, int], order: list[int]) -> str | None:
    parts = [_slot_choice(index, order) for index in joint]
    return None if None in parts else ", ".join(parts)


def _softmax(logits: torch.Tensor) -> np.ndarray:
    x = logits.detach().double().numpy()
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


def joint_candidates(model: LoadedModel, batch: dict, prefix: str, k_a: int, k: int) -> list[tuple[tuple[int, int], float]]:
    """Top-k joint actions (slot a, slot b) for one side with their probabilities p(a) * p(b | a).
    Slot b can't switch to slot a's switch-in or Mega Evolve as well."""
    net = model.battle
    with torch.no_grad():
        p_a = _softmax(net(batch)[f"{prefix}policy"][0, 0])
        legal_a = batch[f"{prefix}legal"][0, 0].numpy()
        top_a = [int(i) for i in np.argsort(-p_a)[:k_a] if legal_a[i] and p_a[i] > 0]
        rows = len(top_a)
        repeated = {key: value.repeat(rows, *[1] * (value.dim() - 1)) for key, value in batch.items()}
        legal_b = repeated[f"{prefix}legal"][:, 1].clone()
        for r, a in enumerate(top_a):
            if 1 <= a <= 6:
                legal_b[r, a] = False
            if a >= 27:
                legal_b[r, 27:] = False
            if not legal_b[r].any():
                legal_b[r, 0] = True
        repeated[f"{prefix}legal"] = torch.stack([repeated[f"{prefix}legal"][:, 0], legal_b], dim=1)
        override = {prefix: torch.tensor(top_a)}
        logits_b = net(repeated, partner_override=override)[f"{prefix}policy"][:, 1]
    joints = []
    for r, a in enumerate(top_a):
        p_b = _softmax(logits_b[r])
        for b in np.argsort(-p_b)[:k]:
            if legal_b[r, b] and p_b[b] > 0:
                joints.append(((a, int(b)), float(p_a[a] * p_b[b])))
    joints.sort(key=lambda x: -x[1])
    return joints[:k]


# ---------------------------------------------------------------------------
# Solving a payoff table
# ---------------------------------------------------------------------------


def solve_matrix(payoff: np.ndarray, iterations: int) -> np.ndarray:
    """Our mixed strategy for a zero-sum matrix game (we maximize `payoff`, rows are ours), by
    regret matching for both players; returns our average strategy."""
    n, m = payoff.shape
    regret_row, regret_col = np.zeros(n), np.zeros(m)
    total_row = np.zeros(n)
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
    return total_row / total_row.sum()


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


class MatrixSearch:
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

    def choose(self, battle: DoubleBattle, ctx: BattleContext, batch: dict, ratings: dict) -> tuple[tuple[int, int], dict]:
        """Our joint action (option index per slot) and a summary for logging."""
        started = time.time()
        deadline = started + self.cfg.time_budget
        own = joint_candidates(self.model, batch, "", self.cfg.slot_a_candidates, self.cfg.own_candidates)
        opp = joint_candidates(self.model, batch, "opp_", self.cfg.slot_a_candidates, self.cfg.opp_candidates)
        if not own:
            raise ValueError("no legal joint actions")
        if len(own) == 1 or not opp:
            return own[0][0], {"reason": "single candidate", "candidates": own}
        with torch.no_grad():
            belief = torch.sigmoid(self.model.battle(batch)["belief"][0]).numpy()
        worlds = sample_worlds(ctx, belief, self.cfg.worlds, self.rng)

        strategies, tables = [], []
        for opp_brought in worlds:
            if time.time() > deadline and strategies:
                break
            world = build_world(battle, ctx, self.team_sets, opp_brought, self.format)
            table = self._world_table(battle, ctx, world, own, opp, ratings, deadline)
            if table is None:
                continue
            payoff, valid_cols = table
            strategies.append(solve_matrix(payoff[:, valid_cols], self.cfg.solver_iterations))
            tables.append(payoff[:, valid_cols].mean(axis=1))
        if not strategies:
            raise SimulatorError("no world could be searched")
        strategy = np.mean(strategies, axis=0)
        pick = int(self.rng.choice(len(own), p=strategy / strategy.sum()))
        summary = {
            "worlds": len(strategies),
            "seconds": round(time.time() - started, 2),
            "candidates": [
                (own[i][0], round(own[i][1], 3), round(float(strategy[i]), 3), round(float(np.mean([t[i] for t in tables])), 3))
                for i in np.argsort(-strategy)[:4]
            ],
        }
        return own[pick][0], summary

    def _world_table(self, battle, ctx, world: World, own, opp, ratings, deadline):
        """Payoff table [own candidates, opponent candidates] of mean win probability, plus the
        opponent columns that are possible in this world."""
        pairs = []
        for i, (own_joint, _) in enumerate(own):
            own_choice = joint_choice(own_joint, world.own_order)
            if own_choice is None:
                return None
            for j, (opp_joint, _) in enumerate(opp):
                opp_choice = joint_choice(opp_joint, world.opp_order)
                if opp_choice is not None:
                    pairs.append((i, j, {battle.player_role: own_choice, battle.opponent_role: opp_choice}))
        if not pairs:
            return None
        seeds = [[int(x) for x in self.rng.integers(1, 2**16, 4)] for _ in range(self.cfg.seeds)]
        chunks = [pairs[k :: len(self.pool)] for k in range(len(self.pool))]

        def run(worker_index: int, chunk):
            if not chunk:
                return []
            worker = self.pool.worker(worker_index)
            key = f"w{next(self.counter)}"
            worker.call("build", key=key, spec=world.spec)
            try:
                reply = worker.call("step", key=key, pov=battle.player_role, choices=[c for _, _, c in chunk], seeds=seeds)
            finally:
                worker.call("drop", key=key)
            out = []
            for n, (i, j, _) in enumerate(chunk):
                for s in range(len(seeds)):
                    out.append((i, j, reply["results"][n * len(seeds) + s]))
            return out

        futures = [self.executor.submit(run, w, chunk) for w, chunk in enumerate(chunks)]
        results = [r for f in futures for r in f.result(timeout=max(1.0, deadline - time.time() + 5))]

        values = np.full((len(own), len(opp)), np.nan)
        sums = np.zeros((len(own), len(opp)))
        counts = np.zeros((len(own), len(opp)))
        rows, positions = [], []
        for i, j, result in results:
            if result.get("error"):
                continue
            if result["ended"]:
                sums[i, j] += 1.0 if result["winner"] == "self" else 0.0 if result["winner"] == "opponent" else 0.5
                counts[i, j] += 1
            else:
                battle_after, ctx_after, decision_type = self._after_turn(battle, ctx, result["log"])
                if self.value_fn is not None:
                    sums[i, j] += self.value_fn(battle_after, ctx_after)
                    counts[i, j] += 1
                    continue
                positions.append((i, j))
                pass_only = [[1] + [0] * 46, [1] + [0] * 46]
                rows.append(battle_arrays_for(self.model, battle_after, ctx_after, ratings, pass_only, decision_type))
        if rows:
            with torch.no_grad():
                win = torch.sigmoid(self.model.battle(to_torch(concat(rows)))["value"]).numpy()
            for (i, j), v in zip(positions, win):
                sums[i, j] += v
                counts[i, j] += 1
        seen = counts > 0
        values[seen] = sums[seen] / counts[seen]
        valid_cols = [j for j in range(len(opp)) if seen[:, j].all()]
        if not valid_cols:
            return None
        return np.nan_to_num(values, nan=0.5), valid_cols

    def _after_turn(self, battle: DoubleBattle, ctx: BattleContext, lines: list[str]):
        """The position after a simulated turn, as (battle, context, decision type): the simulator's
        view of the turn is fed into a copy of the live battle, so it is encoded like any live position."""
        memo: dict = {}
        battle_copy = copy.deepcopy(battle, memo)
        # The context's team sheets never change, so they are shared; its Pokemon and trackers
        # (keyed by id(Pokemon)) are pointed at the copied Pokemon
        ctx_copy = copy.copy(ctx)
        ctx_copy.own_mons = [memo.get(id(m), m) for m in ctx.own_mons]
        ctx_copy.opp_mons = [memo.get(id(m), m) for m in ctx.opp_mons]
        ctx_copy.last_move = {id(memo[k]): v for k, v in ctx.last_move.items() if k in memo}
        ctx_copy.disabled_move = {id(memo[k]): v for k, v in ctx.disabled_move.items() if k in memo}
        matched: set[str] = set()
        new_turn = False
        for line in lines:
            parts = line.split("|")
            if len(parts) < 2 or parts[1] in ("", "t:", "j", "l", "inactive", "split", "gametype", "player", "teamsize",
                                               "gen", "tier", "rule", "start", "win", "tie", "debug", "html", "raw"):
                continue
            if parts[1] == "turn":
                new_turn = True
            try:
                if len(parts) > 3 and parts[1] in ("switch", "drag", "replace"):
                    match_nickname(battle_copy, parts[2], parts[3], matched)
                battle_copy.parse_message(parts)
                track_line(battle_copy, ctx_copy, parts)
            except Exception:
                continue  # a message poke-env can't apply doesn't stop the evaluation
        forget_inactive(ctx_copy)
        return battle_copy, ctx_copy, "turn" if new_turn else "force_switch"

    def close(self):
        self.executor.shutdown(wait=False)
