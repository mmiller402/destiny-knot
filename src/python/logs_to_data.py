"""
Replay-to-data converter for Destiny Knot.

Replays Pokemon Showdown battle logs from each player's point of view (POV), builds
one record per battle per player, and writes the records to the sharded NumPy dataset
(see dataset.py). In memory, a record looks like:

{
  "battle_id", "set_id", "pov", "ratings": {"self", "opponent"},
  "team_sheets": {"self": [6 entries], "opponent": [6 entries]},   # team preview state
  "team_preview": {"decision": {"leads": [slot, slot], "back": [slot | "unknown", ...]}},
  "decisions": [{"state": {...}, "actions": [slot_a, slot_b], "opponent_actions": [slot_a, slot_b]}, ...],
  "opponent_brought_final": {slot: "yes" | "no" | "unknown"},
  "outcome": {"winner", "pov_won", "ended_by", "forfeited_by", "turns"}
}

Each state is captured before the log chunk containing the decision is processed,
so it never contains information revealed by that decision.
"""

import asyncio
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from threading import Thread
from typing import NamedTuple

from poke_env.battle import DoubleBattle, Effect, Move, Pokemon
from poke_env.data import to_id_str
from poke_env.player import Player
from poke_env.ps_client import AccountConfiguration

from dataset import ShardWriter, compute_stats
from embed_state import (
    BattleContext,
    embed_state,
    legal_mask_force_switch,
    legal_mask_turn,
    move_action_index,
    possible_targets,
)

_READER_LOOP: asyncio.AbstractEventLoop | None = None
REPLAYS_DIR = Path(__file__).resolve().parents[2] / "data" / "replays"
LINES_PER_BATCH = 1024  # replay lines handed to the worker pool at a time


class Side(NamedTuple):
    """One player as seen from the POV player's record."""

    own: bool  # True = the POV player, False = the opponent
    role: str  # "p1" / "p2"
    slot_of: dict[str, int]  # poke-env team key -> team-sheet slot (1-6)
    name: str | None  # Showdown username


class SkippedReplay(Exception):
    """A replay that is intentionally left out of the data (not a parsing error)."""


def _init_worker_loop():
    global _READER_LOOP
    _READER_LOOP = asyncio.new_event_loop()
    Thread(target=_READER_LOOP.run_forever, daemon=True).start()


def _team_key(identifier: str) -> str:
    """'p1a: Sneasler' -> 'p1: Sneasler' (poke-env team dict key)."""
    return identifier[:2] + identifier[3:] if identifier[2] != ":" else identifier


def _lines(chunk: str, prefix: str) -> list[list[str]]:
    return [line.split("|") for line in chunk.split("\n") if line.startswith(prefix)]


class LogReader(Player):
    """Follows a battle log with poke-env and records POV states and decisions."""

    MESSAGES_TO_IGNORE = Player.MESSAGES_TO_IGNORE | {"uhtml"}

    def __init__(self, *args, **kwargs):
        super().__init__(start_listening=False, *args, **kwargs)

        async def _noop(*args, **kwargs):
            pass

        self.ps_client.send_message = _noop

    async def _handle_battle_request(self, battle, maybe_default_order: bool = False):
        """Log replay drives the battle; never answer requests."""
        pass

    def choose_move(self, battle):
        """Never called: decisions are read from the log, not chosen."""
        raise NotImplementedError

    async def _process_chunk(self, tag: str, chunk: str):
        split_messages = [m.split("|") for m in f">{tag}\n{chunk}".split("\n")]
        await self._handle_battle_message(split_messages)

    async def follow_log(self, tag: str, log: str) -> dict:
        chunks = log.split("\n|\n")
        replay_id = tag
        # Tournament replays are "smogtours-<format>-<n>"; poke-env expects "battle-<format>-<n>"
        tag = "battle-" + "-".join(tag.split("-")[-2:])
        self.ps_client._battle_locks[tag] = asyncio.Lock()
        battle = await self._create_battle(f">{tag}".split("-"))
        assert isinstance(battle, DoubleBattle)
        battle.logger = None
        await self._process_chunk(tag, chunks[0])
        if "|showteam|" not in chunks[0]:
            raise ValueError("no open team sheets in log")

        pov, opp = battle.player_role, battle.opponent_role
        self._apply_nicknames(battle, log)
        own_team_keys = list(battle.team.keys())
        opp_team_keys = list(battle.opponent_team.keys())
        own_brought = self._brought_by_end(log, pov, own_team_keys)
        ctx = BattleContext(battle, own_brought)
        if any(entry["nature"] is None for entry in ctx.own_sheet + ctx.opp_sheet):
            # Showdown added natures to open team sheets on 2026-05-28; older replays are not used
            raise SkippedReplay("team sheets have no natures")
        if any(entry["ability"] == "illusion" for entry in ctx.own_sheet + ctx.opp_sheet):
            # Illusion credits moves to the wrong Pokemon in the log; these replays are not used
            raise SkippedReplay("Illusion on a team sheet")
        slot_of = {key: i for i, key in enumerate(own_team_keys, start=1)}
        names = dict(re.findall(r"\|player\|(p[12])\|([^|\n]+)\|", log))
        own_side = Side(True, pov, slot_of, names.get(pov))
        opp_side = Side(False, opp, {key: i for i, key in enumerate(opp_team_keys, start=1)}, names.get(opp))

        record = {
            "battle_id": replay_id,
            "set_id": self._set_id(log, replay_id),
            "format": tag.split("-")[-2],
            "pov": pov,
            "ratings": self._ratings(log, pov),
            "team_sheets": {"self": ctx.own_sheet, "opponent": ctx.opp_sheet},
            "team_preview": {"decision": self._team_preview_decision(chunks[1], pov, slot_of, own_brought)},
            "decisions": [],
            # Belief labels: which opponent Pokemon were brought, as known by the end of the game
            "opponent_brought_final": self._brought_by_end(log, opp, opp_team_keys),
        }

        previous_had_turn = False
        for i in range(1, len(chunks)):
            chunk = chunks[i]
            if i > 1 and previous_had_turn:
                state = embed_state(battle, ctx, "turn")
                # A turn can span several chunks when a mid-turn switch (U-turn, Eject
                # Button, ...) interrupts it; moves after that are in later chunks.
                turn_end = i
                while turn_end + 1 < len(chunks) and "|turn|" not in chunks[turn_end]:
                    turn_end += 1
                turn_text = "\n".join(chunks[i : turn_end + 1])
                next_turn_text = "\n".join(chunks[turn_end + 1 : turn_end + 3])
                actions, opponent_actions = (
                    [
                        {
                            **self._turn_action(battle, ctx, chunk, turn_text, next_turn_text, pos, side),
                            "legal": legal_mask_turn(battle, pos, ctx, side.own),
                        }
                        for pos in (0, 1)
                    ]
                    for side in (own_side, opp_side)
                )
                record["decisions"].append({"state": state, "actions": actions, "opponent_actions": opponent_actions})
            elif i > 1 and (_lines(chunk, f"|switch|{pov}") or _lines(chunk, f"|switch|{opp}")):
                # Mid-turn replacement (after a faint, U-turn, Eject Button, ...). Rows where only the
                # opponent replaces are kept as labels for the opponent heads.
                decision_type = "force_switch" if _lines(chunk, f"|switch|{pov}") else "opponent_force_switch"
                state = embed_state(battle, ctx, decision_type)
                actions, opponent_actions = (
                    [
                        {
                            **(action := self._force_switch_action(chunk, side, pos)),
                            "legal": legal_mask_force_switch(battle, action["kind"] == "switch", ctx, side.own),
                        }
                        for pos in (0, 1)
                    ]
                    for side in (own_side, opp_side)
                )
                record["decisions"].append({"state": state, "actions": actions, "opponent_actions": opponent_actions})

            await self._process_chunk(tag, chunk)
            self._track(battle, ctx, chunk)
            previous_had_turn = "|turn|" in chunk

        for decision in record["decisions"]:
            for action in decision["actions"] + decision["opponent_actions"]:
                index = action.get("index")
                action["illegal_per_mask"] = index is not None and action["legal"][index] == 0
        record["outcome"] = self._outcome(log, pov, battle.turn)
        return record

    # ------------------------------------------------------------------
    # Knowledge and labels
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_nicknames(battle: DoubleBattle, log: str):
        """Open team sheets name Pokemon by species, but battle messages use nicknames
        ('p1a: Edward' is the Scizor). Re-key poke-env's team dicts by nickname, matched
        on the species shown when each Pokemon first switches in, so later messages
        find the team-sheet Pokemon instead of creating new ones."""
        for role, attr in ((battle.player_role, "_team"), (battle.opponent_role, "_opponent_team")):
            team: dict[str, Pokemon] = getattr(battle, attr)
            nick_species: dict[str, str] = {}
            for nick, details in re.findall(rf"\|(?:switch|drag|replace)\|{role}[ab]: ([^|]*)\|([^|\n]*)", log):
                nick_species.setdefault(nick, to_id_str(details.split(",")[0]))
            nick_of: dict[int, str] = {}
            for nick, species in nick_species.items():
                candidates = [m for m in team.values() if id(m) not in nick_of]
                match = next((m for m in candidates if m.species == species), None) or next(
                    (m for m in candidates if species.startswith(m.base_species)), None
                )
                if match is None:
                    raise ValueError(f"no team sheet Pokemon matches {role}: {nick} ({species})")
                nick_of[id(match)] = nick
            renamed = {}
            for key, mon in team.items():
                if id(mon) in nick_of:
                    mon._name = nick_of[id(mon)]
                    key = f"{role}: {nick_of[id(mon)]}"
                renamed[key] = mon
            setattr(battle, attr, renamed)

    @staticmethod
    def _brought_by_end(log: str, role: str, team_keys: list[str]) -> dict[int, str]:
        """Which of a player's Pokemon were brought, as shown by the whole replay: the ones that
        came out are 'yes'; once 4 came out the rest are 'no'; otherwise 'unknown'. For the POV
        player this is their own knowledge; for the opponent it is the belief-head label."""
        seen = {
            _team_key(m.group(1))
            for m in re.finditer(rf"\|(?:switch|drag|replace)\|({role}[ab]: [^|]*)\|", log)
        }
        rest = "no" if len(seen) >= 4 else "unknown"
        return {i: ("yes" if key in seen else rest) for i, key in enumerate(team_keys, start=1)}

    @staticmethod
    def _set_id(log: str, replay_id: str) -> str:
        """Best-of-3 set this game belongs to (all games of a set link the same set page);
        the replay itself for games outside a set."""
        match = re.search(r'href="/game-(bestof\d+-[^"]+)"', log)
        return match.group(1) if match else replay_id

    @staticmethod
    def _ratings(log: str, pov: str) -> dict:
        ratings = {}
        for role, rating in re.findall(r"\|player\|(p[12])\|[^|\n]*\|[^|\n]*\|(\d*)", log):
            ratings["self" if role == pov else "opponent"] = int(rating) if rating else None
        return ratings

    @staticmethod
    def _team_preview_decision(chunk: str, pov: str, slot_of: dict, own_brought: dict) -> dict:
        leads = [None, None]
        for parts in _lines(chunk, f"|switch|{pov}"):
            leads[0 if parts[2][2] == "a" else 1] = slot_of[_team_key(parts[2])]
        back = [slot for slot, b in own_brought.items() if b == "yes" and slot not in leads]
        back += ["unknown"] * (2 - len(back))
        # The battle can end at team preview (forfeit/timeout) before any lead is shown
        leads = [lead if lead is not None else "unknown" for lead in leads]
        return {"leads": leads, "back": back}

    def _turn_action(
        self,
        battle: DoubleBattle,
        ctx: BattleContext,
        chunk: str,
        turn_text: str,
        next_turn_text: str,
        pos: int,
        side: Side,
    ) -> dict:
        """Label one active slot's start-of-turn decision for either side.

        `chunk` is the first log chunk of the turn (where chosen switches happen);
        `turn_text` is the whole turn, including chunks after mid-turn switches;
        `next_turn_text` is only used to read the target of a two-turn move.
        """
        role = side.role
        mon = (battle.active_pokemon if side.own else battle.opponent_active_pokemon)[pos]
        if mon is None:
            return {"kind": "no_decision", "index": 0}
        ident = rf"{role}[ab]: {re.escape(mon.name)}"
        sheet_moves = ctx.sheet_moves(mon, own=side.own)
        mega = re.search(rf"\|-mega\|{ident}\|", turn_text) is not None

        forced_reason = None
        if mon.must_recharge:
            forced_reason = "recharge"
        elif mon.preparing:
            forced_reason = "two_turn_move"
        elif Effect.LOCKED_MOVE in mon.effects:
            forced_reason = "locked_move"
        elif Effect.COMMANDER in mon.effects:
            forced_reason = "commander"

        action: dict = {"kind": None, "index": None}
        slot_letter = "a" if pos == 0 else "b"
        own_move_lines = [p for p in _lines(turn_text, "|move|") if re.fullmatch(ident, p[2])]
        move_line = next(
            (p for p in own_move_lines if not any(x.startswith("[from]") for x in p[5:])),
            None,
        )
        if any("[from] lockedmove" in p[5:] or "[from]lockedmove" in p[5:] for p in own_move_lines):
            forced_reason = forced_reason or "locked_move"
            move_line = move_line or next(p for p in own_move_lines if "[from] lockedmove" in p[5:])
        switch_line = next(iter(_lines(chunk, f"|switch|{role}{slot_letter}: ")), None)
        cant_line = next((p for p in _lines(turn_text, "|cant|") if re.fullmatch(ident, p[2])), None)

        move_pos = turn_text.find("|".join(move_line)) if move_line is not None else -1
        encore_pos = turn_text.find(f"|-start|{move_line[2]}|Encore") if move_line is not None else -1
        confused_self_hit = re.search(
            rf"\|-activate\|{ident}\|confusion\n\|-damage\|{ident}\|[^\n]*\[from\] confusion", turn_text
        )

        if switch_line is not None and move_line is None:
            to_slot = side.slot_of[_team_key(switch_line[2])]
            action.update(kind="switch", switch_to=to_slot, index=to_slot)
        elif move_line is not None and 0 <= encore_pos < move_pos:
            # Encore landed earlier this turn and replaced whatever move was chosen
            action.update(kind="hidden", reason="encore_replaced_choice", mega=mega)
        elif move_line is not None:
            fields = self._move_fields(battle, mon, move_line, sheet_moves, mega, turn_text, next_turn_text, side)
            action.update(kind="move", **fields)
        elif confused_self_hit:
            action.update(kind="hidden", reason="confusion", mega=mega)
        elif cant_line is not None:
            action.update(kind="hidden", reason=cant_line[3], mega=mega)
            if len(cant_line) > 4 and cant_line[4]:
                move_id = to_id_str(cant_line[4])
                action.update(move=move_id, move_slot=sheet_moves.index(move_id) if move_id in sheet_moves else None)
        elif re.search(rf"\|faint\|{ident}\n", turn_text + "\n"):
            action.update(kind="hidden", reason="fainted_before_acting", mega=mega)
        elif "|win|" in turn_text or "forfeited." in turn_text:
            if f"|-message|{side.name} forfeited." in turn_text:
                action.update(kind="forfeit")
            else:
                action.update(kind="hidden", reason="battle_ended")
        elif _lines(chunk, f"|drag|{role}{slot_letter}: "):
            action.update(kind="hidden", reason="removed_before_acting", mega=mega)
        else:
            action.update(kind="hidden", reason="unknown", mega=mega)

        if forced_reason is not None:
            action["observed_kind"] = action["kind"]
            action.update(kind="forced", reason=forced_reason, index=None)
        return action

    @staticmethod
    def _move_fields(
        battle: DoubleBattle,
        mon: Pokemon,
        parts: list[str],
        sheet_moves: list[str],
        mega: bool,
        turn_text: str,
        next_turn_text: str,
        side: Side,
    ) -> dict:
        move_id = to_id_str(parts[3])
        move_slot = sheet_moves.index(move_id) if move_id in sheet_moves else None
        target_ident = parts[4] if len(parts) > 4 else ""
        if not target_ident and f"|-prepare|{parts[2]}|{parts[3]}" in turn_text:
            # Two-turn move: if it fires this turn (Electro Shot in rain, Solar Beam in sun)
            # the target is on the |-anim| line; otherwise it shows when it fires next turn
            fired = re.search(
                rf"\|-anim\|{re.escape(parts[2])}\|{re.escape(parts[3])}\|(p[12][ab]: [^|\n]*)", turn_text
            ) or re.search(
                rf"\|move\|{re.escape(parts[2])}\|{re.escape(parts[3])}\|(p[12][ab]: [^|\n]*)\|[^\n]*lockedmove",
                next_turn_text,
            )
            target_ident = fired.group(1) if fired else ""
        if not target_ident:
            # A move blocked by the target's ability (Queenly Majesty, Armor Tail, ...)
            # logs no target; the target is the Pokemon named in the |cant| line
            blocked = re.search(
                rf"\|cant\|(p[12][ab]: [^|]*)\|[^|\n]*\|{re.escape(parts[3])}\|\[of\] {re.escape(parts[2])}",
                turn_text,
            )
            target_ident = blocked.group(1) if blocked else ""
        target = 0
        target_known = True
        move = mon.moves.get(move_id) or Move(move_id, gen=battle.gen)
        # Same target rules as the legal mask (e.g. Curse from a non-Ghost has no target)
        # Targets are relative to the acting Pokemon's side: -1/-2 own side, 1/2 other side
        if possible_targets(battle, move, mon, side.own) != [0]:
            match = re.fullmatch(r"(p[12])([ab]): .*", target_ident)
            if match:
                own = match.group(1) == side.role
                target = (-1 if match.group(2) == "a" else -2) if own else (1 if match.group(2) == "a" else 2)
            else:
                target_known = False
        fields = {"move": move_id, "move_slot": move_slot, "target": target if target_known else None, "mega": mega}
        fields["index"] = (
            move_action_index(move_slot, target, mega) if move_slot is not None and target_known else None
        )
        return fields

    @staticmethod
    def _force_switch_action(chunk: str, side: Side, pos: int) -> dict:
        slot_letter = "a" if pos == 0 else "b"
        switch_line = next(iter(_lines(chunk, f"|switch|{side.role}{slot_letter}: ")), None)
        if switch_line is None:
            return {"kind": "no_decision", "index": 0}
        to_slot = side.slot_of[_team_key(switch_line[2])]
        return {"kind": "switch", "switch_to": to_slot, "index": to_slot}

    @staticmethod
    def _track(battle: DoubleBattle, ctx: BattleContext, chunk: str):
        """Keep track of the last move each Pokemon used and Disable, which poke-env doesn't record."""
        for line in chunk.split("\n"):
            parts = line.split("|")
            if len(parts) < 4:
                continue
            if parts[1] == "move" and not any(x.startswith("[from]") for x in parts[5:]):
                mon = battle.get_pokemon(parts[2])
                ctx.last_move[id(mon)] = to_id_str(parts[3])
            elif parts[1] == "-start" and len(parts) > 4 and parts[3] == "Disable":
                mon = battle.get_pokemon(parts[2])
                ctx.disabled_move[id(mon)] = to_id_str(parts[4])
            elif parts[1] == "-end" and parts[3] in ("Disable", "move: Disable"):
                ctx.disabled_move.pop(id(battle.get_pokemon(parts[2])), None)
        for mon in ctx.own_mons + ctx.opp_mons:
            if not mon.active or mon.fainted:
                ctx.last_move.pop(id(mon), None)
                ctx.disabled_move.pop(id(mon), None)

    @staticmethod
    def _outcome(log: str, pov: str, turns: int) -> dict:
        names = dict(re.findall(r"\|player\|(p[12])\|([^|\n]+)\|", log))
        win = re.search(r"\|win\|([^\n]*)", log)
        winner = win.group(1) if win else None
        forfeit = re.search(r"\|-message\|(.+) forfeited\.", log)
        if forfeit:
            ended_by = "forfeit"
        elif "lost due to inactivity" in log:
            ended_by = "timeout"
        else:
            ended_by = "faint"
        return {
            "winner": "self" if winner == names.get(pov) else "opponent" if winner else None,
            "pov_won": winner == names.get(pov),
            "ended_by": ended_by,
            "forfeited_by": (
                ("self" if forfeit.group(1) == names.get(pov) else "opponent") if forfeit else None
            ),
            "turns": turns,
        }


def process_log(tag: str, log: str, role: str) -> dict:
    """Converts one replay into a record from `role`'s point of view."""
    start = log.index(f"|player|{role}|")
    username = log[start : log.index("\n", start)].split("|")[3]
    assert _READER_LOOP is not None
    player = LogReader(
        account_configuration=AccountConfiguration(username, None),
        battle_format=tag.split("-")[-2],
        log_level=51,
        accept_open_team_sheet=True,
        loop=_READER_LOOP,
    )
    return asyncio.run_coroutine_threadsafe(player.follow_log(tag, log), _READER_LOOP).result()


# Register own team-preview Pokemon too, so open team sheets fill in our team the same way
def patched_register_teampreview_pokemon(self: DoubleBattle, player: str, details: str):
    mon = Pokemon(details=details, gen=self.gen)
    if player != self._player_role:
        self._teampreview_opponent_team.append(mon)
    else:
        self._teampreview_team.append(mon)


DoubleBattle._register_teampreview_pokemon = patched_register_teampreview_pokemon


def team_sheets_have_natures(log: str) -> bool:
    """Cheap pre-check: every packed set in |showteam| has a nature (6th field)."""
    sheets = re.findall(r"\|showteam\|p[12]\|([^\n]*)", log)
    return len(sheets) == 2 and all(
        len(fields := packed.split("|")) > 5 and fields[5]
        for sheet in sheets
        for packed in sheet.split("]")
    )


def replay_files(formats: list[str] | None = None) -> list[Path]:
    """The scraped replay files (data/replays/<format>.jsonl), optionally only some formats."""
    files = sorted(REPLAYS_DIR.glob("*.jsonl"))
    if formats is not None:
        files = [f for f in files if f.stem in formats]
        missing = set(formats) - {f.stem for f in files}
        if missing:
            raise FileNotFoundError(f"no replay file for {sorted(missing)} in {REPLAYS_DIR}")
    return files


def convert_replay(line: str) -> tuple[str, object]:
    """Converts one replay line from both players' sides (runs in a worker process).
    Returns ("ok", [record, record]), ("skipped", None) or ("error", message). Both sides are
    converted before either is returned, so a replay is fully in the dataset or not at all."""
    replay = json.loads(line)
    tag, log = replay["id"], replay["log"]
    if not team_sheets_have_natures(log):
        return "skipped", None
    try:
        return "ok", [process_log(tag, log, role) for role in ("p1", "p2")]
    except SkippedReplay:
        return "skipped", None
    except Exception as e:
        return "error", f"{tag}: {type(e).__name__}: {e}"


def main(out_dir: Path, num_replays: int | None = None, formats: list[str] | None = None, workers: int | None = None):
    """Converts scraped replays into a sharded NumPy dataset in `out_dir` (must not already
    hold shards): one record per player per replay, then the normalization stats. Reads every
    file in data/replays/ (or only `formats`), converting in `workers` processes (default: one
    per CPU thread) and writing in file order. Stops after `num_replays` converted replays if
    given; skipped replays don't count."""
    workers = workers or os.cpu_count() or 1
    writer = ShardWriter(out_dir)
    written = skipped = num_errors = 0
    started = time.time()
    with ProcessPoolExecutor(workers, initializer=_init_worker_loop) as pool:
        for path in replay_files(formats):
            print(f"Converting {path.name} with {workers} workers", flush=True)
            with open(path, "r", encoding="utf-8") as replays:
                while num_replays is None or written < num_replays:
                    lines = list(islice(replays, LINES_PER_BATCH))
                    if not lines:
                        break
                    for status, payload in pool.map(convert_replay, lines, chunksize=8):
                        if num_replays is not None and written >= num_replays:
                            break
                        if status == "ok":
                            for record in payload:
                                writer.add(record)
                            written += 1
                        elif status == "skipped":
                            skipped += 1
                        else:
                            num_errors += 1
                            print(payload, flush=True)
                    minutes = (time.time() - started) / 60
                    print(f"  {written} replays written, {skipped} skipped, {num_errors} errors ({minutes:.1f} min)", flush=True)
    writer.close()
    compute_stats(out_dir)
    print(
        f"Wrote {written} replays ({2 * written} records) in {writer.shard_index} shards to {out_dir}, "
        f"skipped {skipped} replays, {num_errors} errors"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert scraped replays into the sharded NumPy dataset")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "dataset")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many replays")
    parser.add_argument("--formats", nargs="+", default=None, help="only these formats (default: all files)")
    parser.add_argument("--workers", type=int, default=None, help="conversion processes (default: CPU threads)")
    args = parser.parse_args()
    main(args.out, args.limit, args.formats, args.workers)
