"""
Replay-to-data converter for Destiny Knot.

Replays Pokemon Showdown battle logs from one player's point of view (POV), builds
one record per battle, and writes the records to the sharded NumPy dataset
(see dataset.py). In memory, a record looks like:

{
  "battle_id", "pov", "ratings": {"self", "opponent"},
  "team_sheets": {"self": [6 entries], "opponent": [6 entries]},   # team preview state
  "team_preview": {"decision": {"leads": [slot, slot], "back": [slot | "unknown", ...]}},
  "decisions": [{"state": {...}, "actions": [slot_a_action, slot_b_action]}, ...],
  "outcome": {"winner", "pov_won", "ended_by", "forfeited_by", "turns"}
}

Each state is captured before the log chunk containing the decision is processed,
so it never contains information revealed by that decision.
"""

import asyncio
import json
import re
import traceback
from pathlib import Path
from threading import Thread

from poke_env.battle import DoubleBattle, Effect, Move, Pokemon
from poke_env.data import to_id_str
from poke_env.player import Player
from poke_env.ps_client import AccountConfiguration

from dataset import ShardWriter
from embed_state import (
    BattleContext,
    embed_state,
    legal_mask_force_switch,
    legal_mask_turn,
    move_action_index,
)

_READER_LOOP: asyncio.AbstractEventLoop | None = None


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

        pov = battle.player_role
        self._apply_nicknames(battle, log)
        own_team_keys = list(battle.team.keys())
        own_brought = self._own_brought(log, pov, own_team_keys)
        ctx = BattleContext(battle, own_brought)
        if any(entry["nature"] is None for entry in ctx.own_sheet + ctx.opp_sheet):
            # Showdown added natures to open team sheets on 2026-05-28; older replays are not used
            raise SkippedReplay("team sheets have no natures")
        if any(entry["ability"] == "illusion" for entry in ctx.own_sheet + ctx.opp_sheet):
            # Illusion credits moves to the wrong Pokemon in the log; these replays are not used
            raise SkippedReplay("Illusion on a team sheet")
        slot_of = {key: i for i, key in enumerate(own_team_keys, start=1)}

        record = {
            "battle_id": replay_id,
            "pov": pov,
            "ratings": self._ratings(log, pov),
            "team_sheets": {"self": ctx.own_sheet, "opponent": ctx.opp_sheet},
            "team_preview": {"decision": self._team_preview_decision(chunks[1], pov, slot_of, own_brought)},
            "decisions": [],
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
                actions = [
                    {
                        **self._turn_action(battle, ctx, chunk, turn_text, next_turn_text, pos, slot_of),
                        "legal": legal_mask_turn(battle, pos, ctx),
                    }
                    for pos in (0, 1)
                ]
                record["decisions"].append({"state": state, "actions": actions})
            elif i > 1 and _lines(chunk, f"|switch|{pov}"):
                state = embed_state(battle, ctx, "force_switch")
                actions = []
                for pos in (0, 1):
                    action = self._force_switch_action(chunk, pov, pos, slot_of)
                    action["legal"] = legal_mask_force_switch(battle, action["kind"] == "switch", ctx)
                    actions.append(action)
                record["decisions"].append({"state": state, "actions": actions})

            await self._process_chunk(tag, chunk)
            self._track(battle, ctx, chunk)
            previous_had_turn = "|turn|" in chunk

        for decision in record["decisions"]:
            for action in decision["actions"]:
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
    def _own_brought(log: str, pov: str, own_team_keys: list[str]) -> dict[int, str]:
        """The player knows their brought 4; the replay only shows the ones that came out."""
        seen = {
            _team_key(m.group(1))
            for m in re.finditer(rf"\|(?:switch|drag|replace)\|({pov}[ab]: [^|]*)\|", log)
        }
        rest = "no" if len(seen) >= 4 else "unknown"
        return {i: ("yes" if key in seen else rest) for i, key in enumerate(own_team_keys, start=1)}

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
        slot_of: dict,
    ) -> dict:
        """Label one active slot's start-of-turn decision.

        `chunk` is the first log chunk of the turn (where chosen switches happen);
        `turn_text` is the whole turn, including chunks after mid-turn switches;
        `next_turn_text` is only used to read the target of a two-turn move.
        """
        pov = battle.player_role
        mon = battle.active_pokemon[pos]
        if mon is None:
            return {"kind": "no_decision", "index": 0}
        ident = rf"{pov}[ab]: {re.escape(mon.name)}"
        sheet_moves = ctx.sheet_moves(mon, own=True)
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
        switch_line = next(iter(_lines(chunk, f"|switch|{pov}{slot_letter}: ")), None)
        cant_line = next((p for p in _lines(turn_text, "|cant|") if re.fullmatch(ident, p[2])), None)

        move_pos = turn_text.find("|".join(move_line)) if move_line is not None else -1
        encore_pos = turn_text.find(f"|-start|{move_line[2]}|Encore") if move_line is not None else -1
        confused_self_hit = re.search(
            rf"\|-activate\|{ident}\|confusion\n\|-damage\|{ident}\|[^\n]*\[from\] confusion", turn_text
        )

        if switch_line is not None and move_line is None:
            to_slot = slot_of[_team_key(switch_line[2])]
            action.update(kind="switch", switch_to=to_slot, index=to_slot)
        elif move_line is not None and 0 <= encore_pos < move_pos:
            # Encore landed earlier this turn and replaced whatever move was chosen
            action.update(kind="hidden", reason="encore_replaced_choice", mega=mega)
        elif move_line is not None:
            fields = self._move_fields(battle, mon, move_line, sheet_moves, mega, turn_text, next_turn_text)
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
            if f"|-message|{self.username} forfeited." in turn_text:
                action.update(kind="forfeit")
            else:
                action.update(kind="hidden", reason="battle_ended")
        elif _lines(chunk, f"|drag|{pov}{slot_letter}: "):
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
        if battle.get_possible_showdown_targets(move, mon) != [0]:
            match = re.fullmatch(r"(p[12])([ab]): .*", target_ident)
            if match:
                own = match.group(1) == battle.player_role
                target = (-1 if match.group(2) == "a" else -2) if own else (1 if match.group(2) == "a" else 2)
            else:
                target_known = False
        fields = {"move": move_id, "move_slot": move_slot, "target": target if target_known else None, "mega": mega}
        fields["index"] = (
            move_action_index(move_slot, target, mega) if move_slot is not None and target_known else None
        )
        return fields

    @staticmethod
    def _force_switch_action(chunk: str, pov: str, pos: int, slot_of: dict) -> dict:
        slot_letter = "a" if pos == 0 else "b"
        switch_line = next(iter(_lines(chunk, f"|switch|{pov}{slot_letter}: ")), None)
        if switch_line is None:
            return {"kind": "no_decision", "index": 0}
        to_slot = slot_of[_team_key(switch_line[2])]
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


def main(out_dir: Path, num_records: int | None = None, role: str = "p1"):
    """Converts replays into a sharded NumPy dataset in `out_dir` (must not already hold
    shards). Stops after `num_records` battles if given; skipped replays don't count."""
    replay_path = Path(__file__).resolve().parents[2] / "data" / "replay_data.json"

    _init_worker_loop()
    writer = ShardWriter(out_dir)
    written = skipped = num_errors = 0
    with open(replay_path, "r", encoding="utf-8") as replays:
        for line in replays:
            if num_records is not None and written >= num_records:
                break
            replay = json.loads(line)
            tag, log = replay["id"], replay["log"]
            if not team_sheets_have_natures(log):
                skipped += 1
                continue
            try:
                writer.add(process_log(tag, log, role))
                written += 1
            except SkippedReplay:
                skipped += 1
            except Exception as e:
                num_errors += 1
                print(f"{tag}: {type(e).__name__}: {e}")
                traceback.print_exc(limit=2)
    writer.close()
    print(f"Wrote {written} battles in {writer.shard_index} shards to {out_dir}, skipped {skipped} replays, {num_errors} errors")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert replays into the sharded NumPy dataset")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "dataset")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many battles")
    args = parser.parse_args()
    main(args.out, args.limit)
