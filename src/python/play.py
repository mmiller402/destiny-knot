"""
Destiny Knot Showdown player: accepts challenges from chosen users and plays them with the models.

Usage (from src/python):

    # local server (showdown-server/, started with `node pokemon-showdown start --no-security 8000`)
    python play.py --server local --team ../../teams/test_team.txt --opponents gingerific

    # official server: set the account password first (never passed on the command line)
    #   PowerShell:  $env:DESTINY_KNOT_PASSWORD = "..."
    python play.py --server showdown --team ../../teams/test_team.txt --opponents gingerific

The bot accepts one challenge at a time, in the given format only (default Reg M-C Bo3 with open
team sheets), and keeps accepting until stopped (Ctrl+C). Moves are sampled in proportion to the
model's probabilities over the legal options. If anything goes wrong while choosing, it plays a
random legal move instead of timing out, and logs the error.

An untrained checkpoint plays almost randomly; it is only for testing the pipeline. On the official
server an untrained checkpoint is refused unless --allow-untrained is given.
"""

import argparse
import asyncio
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ShowdownServerConfiguration
from poke_env.battle import AbstractBattle, DoubleBattle
from poke_env.player import DoubleBattleOrder, Player
from poke_env.teambuilder import ConstantTeambuilder

from checkpoint import LoadedModel, load_checkpoint
from decision_log import DecisionLog, joint_label, label_search, option_label, position, species_name, top_options
from search import MatrixSearch, SearchConfig, can_search
from simulator import SimPool
from timer import TimeSchedule, TimerState, parse as parse_timer, pokemon_left
from embed_state import BattleContext
from live import (
    LiveBattle,
    battle_batch,
    forget_inactive,
    match_nickname,
    option_order,
    request_legal_masks,
    sample,
    team_preview_batch,
    track_line,
)

DEFAULT_FORMAT = "gen9championsvgc2026regmcbo3"
DEFAULT_USERNAME = "destinyknotbot"
PASSWORD_ENV = "DESTINY_KNOT_PASSWORD"
REPO = Path(__file__).resolve().parents[2]

log = logging.getLogger("destiny_knot")


class DestinyKnotPlayer(Player):
    def __init__(self, model: LoadedModel, own_rating: float, seed: int | None = None,
                 search_config: SearchConfig | None = None, sim_workers: int = 0, log_dir: Path | None = None,
                 request_timer: bool = False, **kwargs):  # fmt: skip
        """`log_dir`: write every decision to <log_dir>/decisions.jsonl (see decision_log.py) and
        each finished battle's replay to <log_dir>/replays/. `request_timer`: turn Showdown's battle
        timer on in every battle (the search's time then follows it, see timer.py)."""
        self.request_timer = request_timer
        self.timers: dict[str, TimerState] = {}  # battle tag -> latest "Time left" from Showdown
        self.timer_requested: set[str] = set()
        config = search_config or SearchConfig()
        self.schedule = TimeSchedule(budget=config.time_budget, switch_budget=config.switch_budget)
        self.decisions = DecisionLog(log_dir) if log_dir is not None else None
        url = getattr(kwargs.get("server_configuration"), "websocket_url", "") or ""
        self.server_name = "local" if ("localhost" in url or "127.0.0.1" in url) else "showdown"
        if log_dir is not None:
            kwargs.setdefault("save_replays", str(Path(log_dir) / "replays"))
        super().__init__(**kwargs)
        self.model = model
        # opponent rating unknown in challenges; "format" rides along for the encoder
        self.ratings = {"self": own_rating, "opponent": None, "format": kwargs.get("battle_format", "")}
        self.rng = np.random.default_rng(seed)
        self.live: dict[str, LiveBattle] = {}
        team = kwargs.get("team")
        self.team_sets = ConstantTeambuilder(team).team if isinstance(team, str) else []
        # Search (optional): Showdown simulator workers + one-turn matrix search
        self.search = None
        if search_config is not None and sim_workers > 0:
            pool = SimPool(sim_workers)
            self.search = MatrixSearch(model, pool, self.team_sets, kwargs.get("battle_format", ""), search_config, self.rng)

    def update_team(self, team):
        """Switches to another team (between battles); the search builds its worlds from it."""
        super().update_team(team)
        self.team_sets = ConstantTeambuilder(team).team if isinstance(team, str) else []
        if getattr(self, "search", None) is not None:
            self.search.team_sets = self.team_sets

    def _fill_own_sets(self, battle: DoubleBattle):
        """Showdown's request doesn't include natures; take them (and anything else missing)
        from our own team file so our team sheet matches what the open team sheet shows."""
        for mon in battle.team.values():
            tb = next((t for t in self.team_sets if t.species and mon.identifies_as(t.species)), None) or next(
                (t for t in self.team_sets if t.nickname and mon.identifies_as(t.nickname)), None
            )
            if tb is None:
                continue
            if not mon.nature and tb.nature:
                mon._nature = tb.nature
            if not mon.item and tb.item:
                mon.item = tb.item

    # -- message hooks: keep team sheets matched to nicknames, track last move / Disable -----

    async def _handle_battle_message(self, split_messages):
        tag = split_messages[0][0][1:] if split_messages and split_messages[0] else ""
        battle = self.battles.get(tag)
        if isinstance(battle, DoubleBattle):
            matched = self.live.setdefault(tag, LiveBattle()).matched_keys
            for parts in split_messages[1:]:
                if len(parts) > 3 and parts[1] in ("switch", "drag", "replace"):
                    try:
                        match_nickname(battle, parts[2], parts[3], matched)
                    except Exception:  # never break message handling
                        log.warning("nickname matching failed for %s", parts, exc_info=True)
        if self.request_timer and tag.startswith("battle-") and tag not in self.timer_requested:
            self.timer_requested.add(tag)
            await self.ps_client.send_message("/timer on", tag)
        for parts in split_messages[1:]:
            if len(parts) > 2 and parts[1] == "inactive":
                timer = parse_timer("|".join(parts[2:]))  # the message itself contains "|"
                if timer is not None:
                    self.timers[tag] = timer
            if len(parts) > 2 and parts[1] == "error" and battle is not None:
                # e.g. a move blocked by the opponent's Imprison, which Showdown only reveals when tried:
                # the choice above was not played, and poke-env chooses again
                self._record({"battle": tag, "turn": battle.turn, "kind": "rejected", "message": parts[2]})
        await super()._handle_battle_message(split_messages)
        battle = self.battles.get(tag)
        live = self.live.get(tag)
        if isinstance(battle, DoubleBattle) and live is not None and live.ctx is not None:
            for parts in split_messages[1:]:
                try:
                    track_line(battle, live.ctx, parts)
                except Exception:  # tracking is best-effort; never break message handling
                    log.debug("tracking failed for %s", parts, exc_info=True)
            forget_inactive(live.ctx)

    # -- decisions ------------------------------------------------------------------------

    def teampreview(self, battle: AbstractBattle) -> str:
        assert isinstance(battle, DoubleBattle)
        try:
            return self._teampreview(battle)
        except Exception:
            log.exception("team preview failed in %s; choosing randomly", battle.battle_tag)
            return self.random_teampreview(battle)

    def _teampreview(self, battle: DoubleBattle) -> str:
        n_own = len(battle.team)
        self._fill_own_sets(battle)
        ctx = BattleContext(battle, {slot: "unknown" for slot in range(1, n_own + 1)})
        live = self.live.setdefault(battle.battle_tag, LiveBattle())
        live.ctx = ctx
        net = self.model.team_preview
        with torch.no_grad():
            batch = team_preview_batch(self.model, battle, ctx, self.ratings)
            out = net(batch)
            present = [1] * n_own + [0] * (6 - n_own)
            a, _ = sample(out["lead_a"][0], present, self.rng)
            b, _ = sample(out["lead_b"][0, a], [p and i != a for i, p in enumerate(present)], self.rng)
            batch["tp_leads"] = torch.tensor([[a, b]])
            out = net(batch)
            rest = [p and i not in (a, b) for i, p in enumerate(present)]
            x, _ = sample(out["back_1"][0], rest, self.rng)
            y, _ = sample(out["back_2"][0, x], [r and i != x for i, r in enumerate(rest)], self.rng)
        live.selected = [a + 1, b + 1, x + 1, y + 1]
        ctx.own_brought = {slot: ("yes" if slot in live.selected else "no") for slot in range(1, n_own + 1)}
        for slot in live.selected:
            ctx.own_mons[slot - 1]._selected_in_teampreview = True
        names = [ctx.own_mons[s - 1].species for s in live.selected]
        log.info("%s team preview: leads %s, back %s", battle.battle_tag, names[:2], names[2:])
        self._record({"battle": battle.battle_tag, "kind": "team preview",
                      "leads": [species_name(ctx.own_mons[s - 1]) for s in live.selected[:2]],
                      "back": [species_name(ctx.own_mons[s - 1]) for s in live.selected[2:]],
                      "opponent_team": [species_name(m) for m in ctx.opp_mons]})  # fmt: skip
        return "/team " + "".join(str(s) for s in live.selected)

    async def choose_move(self, battle: AbstractBattle):
        assert isinstance(battle, DoubleBattle)
        try:
            # On a worker thread, so the Showdown connection stays responsive while searching
            return await asyncio.get_running_loop().run_in_executor(None, self._choose_move, battle)
        except Exception:
            log.exception("choosing failed in %s turn %s; playing a random legal move", battle.battle_tag, battle.turn)
            return self.choose_random_doubles_move(battle)

    def _choose_move(self, battle: DoubleBattle) -> DoubleBattleOrder:
        started = time.time()
        live = self.live.setdefault(battle.battle_tag, LiveBattle())
        if live.ctx is None:  # e.g. reconnected mid-battle: rebuild what we know
            own = {s: ("yes" if m.revealed or m.active else "unknown") for s, m in enumerate(battle.team.values(), start=1)}
            live.ctx = BattleContext(battle, own)
        ctx = live.ctx
        masks, forced = request_legal_masks(battle, ctx)
        net = self.model.battle
        batch = battle_batch(self.model, battle, ctx, self.ratings, masks)
        record = None
        if self.decisions is not None:
            record = {"battle": battle.battle_tag, "turn": battle.turn,
                      "kind": "replacement" if any(battle.force_switch) else "turn", "position": position(battle)}  # fmt: skip
        tag = battle.battle_tag
        switch = any(battle.force_switch)
        deadline = lambda: self.schedule.deadline(started, self.timers.get(tag), pokemon_left(battle), switch)  # noqa: E731
        timer = self.timers.get(tag)
        if record is not None and timer is not None:
            record["timer"] = {"turn_left": timer.turn_left, "total_left": timer.total_left,
                               "planned": round(deadline() - started, 1)}  # fmt: skip
        if self.search is None:
            how = "model (search off)"
        elif not can_search(battle, forced):
            how = "model (not searched: mid-turn switch or a forced move such as Recharge)"
        elif deadline() - time.time() < 1.5:
            how = "model (not searched: too little time left on Showdown's timer)"
        else:
            history: list = []  # how the mix moved while searching: [seconds, [[label, weight], ...]] per snapshot

            def progress(snapshot: dict):
                mix = [[joint_label(battle, ctx, True, j), w, v] for j, w, v in snapshot["mix"][:8]]
                if mix:  # (the first snapshot comes before any world is solved)
                    history.append([snapshot["elapsed"], [[label, w] for label, w, _ in mix]])
                self.decisions.write_live(tag, {
                    "server": self.server_name, "player": self.username, "battle": tag, "turn": battle.turn,
                    "kind": record["kind"], "updated": time.time(), **snapshot, "mix": mix, "history": history,
                })  # fmt: skip

            try:
                (a, b), summary = self.search.choose(battle, ctx, batch, self.ratings, masks, deadline=deadline,
                                                     progress=progress if record is not None else None)  # fmt: skip
                detail = summary.pop("detail", None)
                log.info("%s turn %s: search -> %s %s", battle.battle_tag, battle.turn, (a, b), summary)
                if record is not None:
                    t0 = time.time()
                    labelled = label_search(battle, ctx, detail) if detail else None
                    if detail and detail.get("worlds"):
                        # The search leaves time for this before the deadline (the choice is sent after it)
                        per_world = (time.time() - t0) / len(detail["worlds"])
                        self.search.finish_per_world = 0.7 * self.search.finish_per_world + 0.3 * per_world
                    self._record({**record, "how": "search", "seconds": summary.get("seconds"),
                                  "effort": {k: summary.get(k) for k in ("worlds", "worlds_drawn", "simulations", "rounds")},
                                  "chosen": [option_label(battle, ctx, True, 0, a), option_label(battle, ctx, True, 1, b)],
                                  "search": labelled, "sent_after": round(time.time() - started, 2),
                                  "progress": history + ([[summary.get("seconds"), [[label, w] for label, w, _ in labelled["mix"][:8]]]]
                                                         if labelled and history else [])})  # fmt: skip
                return DoubleBattleOrder(option_order(battle, ctx, 0, a), option_order(battle, ctx, 1, b))
            except Exception as e:
                log.warning("search failed in %s turn %s; sampling from the model", battle.battle_tag, battle.turn, exc_info=True)
                how = f"model (search failed: {e!r:.300})"
            finally:
                if self.decisions is not None:
                    self.decisions.clear_live(tag)
        with torch.no_grad():
            out = net(batch)
            value = float(torch.sigmoid(out["value"][0]))
            a, probs_a = sample(out["policy"][0, 0], masks[0], self.rng)
            # Slot b can't switch to the same Pokemon or Mega Evolve as well
            mask_b = list(masks[1])
            if 1 <= a <= 6:
                mask_b[a] = 0
            if a >= 27:
                mask_b[27:] = [0] * 20
            if sum(mask_b) == 0:
                mask_b[0] = 1
            batch["legal"][0, 1] = torch.tensor(mask_b, dtype=torch.bool)
            out = net(batch, partner_override={"": torch.tensor([a])})
            b, probs_b = sample(out["policy"][0, 1], mask_b, self.rng)
        orders = [
            forced[pos] or option_order(battle, ctx, pos, choice) for pos, choice in ((0, a), (1, b))
        ]
        self._log_choice(battle, probs_a, probs_b, a, b)
        if record is not None:
            chosen = [f"forced: {forced[pos].message}" if forced[pos] else option_label(battle, ctx, True, pos, choice)
                      for pos, choice in ((0, a), (1, b))]  # fmt: skip
            self._record({**record, "how": how, "chosen": chosen, "value": round(value, 6),
                          "model": {"a": top_options(battle, ctx, 0, probs_a), "b": top_options(battle, ctx, 1, probs_b)}})  # fmt: skip
        return DoubleBattleOrder(orders[0], orders[1])

    def _record(self, record: dict):
        """Writes a decision-log line; logging never affects play."""
        if self.decisions is None:
            return
        try:
            battle = self.battles.get(record.get("battle", ""))
            self.decisions.write({
                "server": self.server_name, "player": self.username,
                "role": getattr(battle, "player_role", None), "opponent": getattr(battle, "opponent_username", None),
                **record,
            })  # fmt: skip
        except Exception:
            log.warning("writing the decision log failed", exc_info=True)

    def _log_choice(self, battle, probs_a, probs_b, a, b):
        if not log.isEnabledFor(logging.INFO):
            return
        top = lambda p: ", ".join(f"{i}:{p[i]:.2f}" for i in np.argsort(-p)[:3] if p[i] > 0)
        log.info("%s turn %s: slot a -> %d (top %s) | slot b -> %d (top %s)",
                 battle.battle_tag, battle.turn, a, top(probs_a), b, top(probs_b))  # fmt: skip

    def _battle_finished_callback(self, battle: AbstractBattle):
        result = "won" if battle.won else "lost" if battle.lost else "tied"
        log.info("%s finished: %s", battle.battle_tag, result)
        self.timers.pop(battle.battle_tag, None)
        replay = Path(self._save_replays) / f"{self.username} - {battle.battle_tag}.html" if self._save_replays else None
        self._record({"battle": battle.battle_tag, "kind": "result", "result": result, "turns": battle.turn,
                      "replay": str(replay.resolve()) if replay else None})  # fmt: skip
        self.live.pop(battle.battle_tag, None)


async def serve(player: DestinyKnotPlayer, opponents: list[str] | None, games: int | None):
    """Accepts challenges one at a time until stopped (or `games` battles)."""
    played = 0
    who = ", ".join(opponents) if opponents else "anyone"
    while games is None or played < games:
        log.info("Waiting for a %s challenge from %s", player.format, who)
        await player.accept_challenges(opponents, 1)
        played += 1


def main():
    parser = argparse.ArgumentParser(description="Play Destiny Knot on Pokemon Showdown")
    parser.add_argument("--server", choices=["local", "showdown"], default="local")
    parser.add_argument("--team", type=Path, required=True, help="team file (Showdown export or packed)")
    parser.add_argument("--opponents", nargs="+", required=True, help="usernames allowed to challenge the bot")
    parser.add_argument("--checkpoint", type=Path, default=REPO / "models" / "destiny_knot.pt",
                        help="model checkpoint (models/untrained.pt for pipeline tests)")
    parser.add_argument("--username", default=DEFAULT_USERNAME)
    parser.add_argument("--format", default=DEFAULT_FORMAT)
    parser.add_argument("--rating", type=float, default=1600.0, help="own rating fed to the models")
    parser.add_argument("--games", type=int, default=None, help="stop after this many accepted challenges")
    parser.add_argument("--allow-untrained", action="store_true", help="allow an untrained model on the official server")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-search", action="store_true", help="play from the model alone (no simulator search)")
    parser.add_argument("--search-time", type=float, default=SearchConfig.time_budget, help="most seconds of search per decision (less as Showdown's timer runs down)")
    parser.add_argument("--switch-time", type=float, default=SearchConfig.switch_budget, help="most seconds of search for replacing a fainted Pokemon")
    parser.add_argument("--sim-workers", type=int, default=8, help="Showdown simulator processes for the search")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-dir", type=Path, default=REPO / "logs" / "play",
                        help="decision log (decisions.jsonl) and battle replays (replays/)")
    parser.add_argument("--no-decision-log", action="store_true", help="don't write the decision log or replays")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    if not args.checkpoint.exists():
        raise SystemExit(f"No checkpoint at {args.checkpoint}: train one with train.py, or pass --checkpoint")
    model = load_checkpoint(args.checkpoint)
    if not model.trained:
        log.warning("Checkpoint %s is UNTRAINED: moves are close to random (pipeline testing only)", args.checkpoint)
        if args.server == "showdown" and not args.allow_untrained:
            raise SystemExit("Refusing to play an untrained model on the official server (use --allow-untrained to override)")

    password = os.environ.get(PASSWORD_ENV) or None
    if args.server == "showdown" and password is None:
        log.warning("%s is not set; logging in without a password only works for unregistered names", PASSWORD_ENV)
    server = ShowdownServerConfiguration if args.server == "showdown" else LocalhostServerConfiguration

    player = DestinyKnotPlayer(
        model,
        args.rating,
        seed=args.seed,
        search_config=None if args.no_search else SearchConfig(time_budget=args.search_time, switch_budget=args.switch_time),
        sim_workers=0 if args.no_search else args.sim_workers,
        account_configuration=AccountConfiguration(args.username, password),
        battle_format=args.format,
        team=args.team.read_text(encoding="utf-8"),
        server_configuration=server,
        accept_open_team_sheet=True,
        max_concurrent_battles=1,
        log_level=logging.WARNING,
        log_dir=None if args.no_decision_log else args.log_dir,
    )
    if not args.no_decision_log:
        log.info("Decision log and replays: %s", args.log_dir)
    try:
        asyncio.run(serve(player, args.opponents, args.games))
    except KeyboardInterrupt:
        log.info("Stopped")


if __name__ == "__main__":
    main()
