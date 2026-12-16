"""
Tournament: the bot pilots every team of an event's Top 8 in a single-elimination bracket of
best-of-3 sets on the local Showdown server, seeded by the teams' real placings (1 v 8, 4 v 5, 2 v 7,
3 v 6), with Showdown's battle timer on as at a real event. Every game can be watched live in the
local client, and the bot's reasoning followed in the reasoning panel (both sides are the bot).

Usage (from src/python, with the local server running on port 8000):

    python tournament.py --event "2027 Stuttgart"
    python tournament.py --event "2027 Frankfurt" --no-pause

Teams come from data/teams/metavgc-m-c (fetch_teams.py) and its index.json, which names each team's
placing ("#3rd - <player> at <event>"). Two bot processes play every set: "DKHigherSeed" (accepts the
challenge) pilots the better-seeded team and "DKLowerSeed" the other, each with its own simulator
workers and model. Before each set the bracket is printed and the tournament waits for Enter (unless
--no-pause); each game's battle room link is printed as it starts. Decision logs and replays go to
logs/tournament/<event>-<date-time>/a (higher seed) and /b (lower seed), where the reasoning server
finds them.
"""

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLACE = re.compile(r"^#(\d+)(?:st|nd|rd|th) - (.+?) at (.+)$")
FIRST_ROUND = [(1, 8), (4, 5), (2, 7), (3, 6)]  # quarterfinal seeds; neighbours meet in the semifinals
ROUND_NAMES = ["Quarterfinal", "Semifinal", "Final"]
CLIENT = "https://localhost.psim.us"
SHOWDOWN = "http://localhost:8000"
REASONING = "http://127.0.0.1:8765/api/battles"
NAMES = {"a": "DKHigherSeed", "b": "DKLowerSeed"}


@dataclass
class Team:
    seed: int
    player: str
    key: str  # team file name (index.json key)
    export: str
    record: str | None
    species: list[str] = field(default_factory=list)

    def label(self) -> str:
        return f"({self.seed}) {self.player}"

    def core(self) -> str:
        return " / ".join(self.species)


def load_top8(teams_dir: Path, event: str) -> list[Team]:
    """The event's Top 8 from the index, seed = placing (one team per placing, 1-8)."""
    index = json.loads((teams_dir / "index.json").read_text(encoding="utf-8"))
    by_place: dict[int, Team] = {}
    for key, entry in index.items():
        m = PLACE.match(entry.get("description") or "")
        if not m or event.lower() not in m.group(3).lower():
            continue
        place = int(m.group(1))
        path = teams_dir / f"{key}.txt"
        if place > 8 or place in by_place or not path.exists():
            continue
        export = path.read_text(encoding="utf-8")
        species = [block.strip().splitlines()[0].split(" @ ")[0].strip() for block in export.strip().split("\n\n") if block.strip()]
        by_place[place] = Team(place, m.group(2).strip(), key, export, entry.get("record"), species)
    missing = [p for p in range(1, 9) if p not in by_place]
    if missing:
        raise SystemExit(f"no team for place(s) {missing} at an event matching {event!r}")
    return [by_place[p] for p in range(1, 9)]


def reachable(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3):
            return True
    except Exception:
        return False


class _DropConnectionErrors(logging.Filter):
    """poke-env logs a full traceback when the server goes away; the tournament reports it in one line."""

    def filter(self, record: logging.LogRecord) -> bool:
        from websockets.exceptions import ConnectionClosed

        exc = record.exc_info[1] if record.exc_info else None
        if exc is None and record.args and isinstance(record.args, dict):
            exc = record.args.get("exception")  # asyncio's "Task exception was never retrieved"
        lost = (OSError, ConnectionError, ConnectionClosed)
        return not isinstance(exc, lost) and "close frame" not in record.getMessage()


def apply_saved(rounds: list[list], r: int, saved: dict | None, by_label: dict) -> list[str]:
    """Fills round r's finished sets from a saved tournament.json (`--resume`): a set counts when the
    saved one is the same pairing and has a winner. Returns a line per set filled."""
    saved_round = saved["rounds"][r] if saved and r < len(saved["rounds"]) else []
    lines = []
    for m, (high, low, _, _) in enumerate(rounds[r]):
        match = saved_round[m] if m < len(saved_round) else {}
        if match.get("winner") and (match["higher"], match["lower"]) == (high.label(), low.label()):
            rounds[r][m] = (high, low, by_label[match["winner"]], match["score"])
            title = f"{ROUND_NAMES[r]} {m + 1 if r < 2 else ''}".strip()
            lines.append(f"{title}: {match['winner']} won {match['score']} (saved result)")
    return lines


def run_side(role: str, args, commands, results, barrier):
    """One bot process: plays a set for every command (team export), reporting each new battle room
    (the higher seed's side only, to avoid duplicates) and the set's game score."""
    import torch

    from checkpoint import load_checkpoint
    from play import DestinyKnotPlayer
    from poke_env import AccountConfiguration, LocalhostServerConfiguration
    from search import SearchConfig

    torch.set_num_threads(args.torch_threads)
    logging.basicConfig(level=logging.WARNING, format=f"[{role}] %(asctime)s %(levelname)s %(message)s")
    model = load_checkpoint(args.checkpoint)
    search = SearchConfig(time_budget=args.search_time, switch_budget=args.switch_time, opponent_spreads="table")
    opponent = NAMES["b" if role == "a" else "a"]
    player = DestinyKnotPlayer(
        model, args.rating, seed=args.seed + (role == "b"), search_config=search, sim_workers=args.workers,
        account_configuration=AccountConfiguration(NAMES[role], None), battle_format=args.format,
        team=args.first_team, server_configuration=LocalhostServerConfiguration, accept_open_team_sheet=True,
        max_concurrent_battles=1, log_level=logging.WARNING, log_dir=args.log_dir / role, request_timer=True,
    )  # fmt: skip
    player.ps_client.logger.addFilter(_DropConnectionErrors())
    logging.getLogger("asyncio").addFilter(_DropConnectionErrors())

    async def watch_connection():
        """poke-env keeps waiting after the server connection drops: report it so the tournament stops."""
        while True:
            await asyncio.sleep(2.0)
            if player.ps_client._listening_coroutine.done():
                results.put(("error", role, f"{NAMES[role]} lost its connection to the Showdown server ({SHOWDOWN})"))
                return

    async def report_battles(stop: asyncio.Event):
        seen = set(player.battles)
        while not stop.is_set():
            for tag in list(player.battles):
                if tag not in seen:
                    seen.add(tag)
                    results.put(("battle", role, tag))
            await asyncio.sleep(1.0)

    async def main():
        try:
            await player.ps_client.wait_for_login()
        except AssertionError:
            results.put(("error", role, f"{NAMES[role]} couldn't log in to the Showdown server ({SHOWDOWN})"))
            return
        watcher_task = asyncio.create_task(watch_connection())  # noqa: F841 (runs until the process ends)
        loop = asyncio.get_running_loop()
        while True:
            command = await loop.run_in_executor(None, commands.get)
            if command is None:
                return
            k, export = command
            player.update_team(export)
            await loop.run_in_executor(None, barrier.wait)  # both sides ready for set k
            before = set(player.battles)
            stop = asyncio.Event()
            watcher = asyncio.create_task(report_battles(stop)) if role == "a" else None
            try:
                if role == "a":
                    await asyncio.wait_for(player.accept_challenges(opponent, 1), args.set_timeout)
                else:
                    await asyncio.sleep(1.0)  # let the higher seed start listening
                    await asyncio.wait_for(player.send_challenges(opponent, 1), args.set_timeout)
            finally:
                stop.set()
                if watcher is not None:
                    await watcher
            # The set's score from its own battles, once each has finished (poke-env's running win
            # counters can lag behind the end of the last game)
            games = [b for tag, b in player.battles.items() if tag not in before]
            for _ in range(60):
                if all(b.finished for b in games):
                    break
                await asyncio.sleep(0.5)
            won = sum(1 for b in games if b.won)
            lost = sum(1 for b in games if b.finished and not b.won)
            results.put(("set", role, k, won, lost))

    try:
        asyncio.run(main())
    finally:
        if player.search is not None:
            player.search.pool.close()


def print_bracket(rounds: list[list[tuple[Team, Team, Team | None, str]]]):
    for r, matches in enumerate(rounds):
        print(f"  {ROUND_NAMES[r]}s:" if r < 2 else "  Final:")
        for high, low, winner, score in matches:
            result = f"  ->  {winner.label()} wins {score}" if winner else ""
            print(f"    {high.label():30s} vs {low.label():30s}{result}")


def main():
    parser = argparse.ArgumentParser(description="An 8-team single-elimination tournament piloted by Destiny Knot")
    parser.add_argument("--event", default="2027 Stuttgart", help="event whose Top 8 plays (matched in index.json)")
    parser.add_argument("--teams-dir", type=Path, default=REPO / "data" / "teams" / "metavgc-m-c")
    parser.add_argument("--checkpoint", type=Path, default=REPO / "models" / "destiny_knot.pt")
    parser.add_argument("--search-time", type=float, default=55.0,
                        help="most seconds of search per decision; Showdown's timer (55 s per turn, 7 min per game) lowers it")  # fmt: skip
    parser.add_argument("--switch-time", type=float, default=10.0, help="most seconds for replacing a fainted Pokemon")
    parser.add_argument("--workers", type=int, default=6, help="simulator processes per side")
    parser.add_argument("--torch-threads", type=int, default=2, help="PyTorch threads per side")
    parser.add_argument("--format", default="gen9championsvgc2026regmcbo3")
    parser.add_argument("--rating", type=float, default=1600.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set-timeout", type=float, default=5400.0, help="seconds before a set counts as stuck")
    parser.add_argument("--no-pause", action="store_true", help="don't wait for Enter before each set")
    parser.add_argument("--max-sets", type=int, default=7, help="stop after this many sets (for testing)")
    parser.add_argument("--log-dir", type=Path, default=None, help="default: logs/tournament/<event>-<date-time>")
    parser.add_argument("--resume", type=Path, default=None, metavar="LOG_DIR",
                        help="continue the bracket saved in LOG_DIR/tournament.json (finished sets are kept, an unfinished "
                             "one is played again) and keep logging there")  # fmt: skip
    args = parser.parse_args()
    saved = None
    if args.resume is not None:
        state = args.resume / "tournament.json"
        if not state.is_file():
            raise SystemExit(f"{state} doesn't exist: nothing to resume")
        saved = json.loads(state.read_text(encoding="utf-8"))
        args.event, args.log_dir = saved["event"], args.resume
    slug = re.sub(r"[^a-z0-9]+", "-", args.event.lower()).strip("-")
    args.log_dir = args.log_dir or REPO / "logs" / "tournament" / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}"
    args.log_dir = args.log_dir.resolve()  # replay paths in the logs are absolute (the reasoning server reads them)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    if not reachable(SHOWDOWN):
        raise SystemExit(f"The local Showdown server isn't answering at {SHOWDOWN}. Start it from the repository root with:\n"
                         "  node showdown-server/pokemon-showdown start --no-security 8000")  # fmt: skip
    if not reachable(REASONING):
        print(f"Note: the reasoning server isn't answering ({REASONING}); the DK panel will be empty until it runs:\n"
              "  src/python/.venv/Scripts/python.exe src/python/reasoning_server.py\n")  # fmt: skip
    seeds = load_top8(args.teams_dir, args.event)
    args.first_team = seeds[0].export  # replaced before every set
    print(f"Destiny Knot plays the {args.event} Top 8 (single elimination, best-of-3, Showdown's timer on)")
    for t in seeds:
        print(f"  {t.label():32s} {t.core()}  [{t.record or 'record n/a'}]")
    print(f"Search: up to {args.search_time:g} s per decision ({args.switch_time:g} s to replace a fainted Pokemon), "
          f"{args.workers} simulator processes per side")
    print(f"Watch in {CLIENT} (each game's link is printed below); reasoning in the DK panel")
    print(f"Logs and replays: {args.log_dir}\n")

    ctx = mp.get_context("spawn")
    commands = {"a": ctx.Queue(), "b": ctx.Queue()}
    results, barrier = ctx.Queue(), ctx.Barrier(2)
    procs = [ctx.Process(target=run_side, args=(role, args, commands[role], results, barrier), daemon=True) for role in ("a", "b")]
    for p in procs:
        p.start()

    rounds: list[list] = [[(seeds[h - 1], seeds[l - 1], None, "") for h, l in FIRST_ROUND], [], []]
    state_file = args.log_dir / "tournament.json"
    started = time.time()
    k = 0
    by_label = {t.label(): t for t in seeds}
    try:
        for r in range(3):
            for title in apply_saved(rounds, r, saved, by_label):
                print(title)
            for m, (high, low, done, _) in enumerate(rounds[r]):
                if done is not None:
                    continue
                if k >= args.max_sets:
                    raise StopIteration
                print("Bracket:")
                print_bracket(rounds)
                title = f"{ROUND_NAMES[r]} {m + 1 if r < 2 else ''}".strip()
                print(f"\nNext: {title}: {high.label()} ({high.core()})\n  vs {low.label()} ({low.core()})")
                if not args.no_pause:
                    input("Press Enter to start the set... ")
                print(f"{title} started ({(time.time() - started) / 60:.0f} min in)", flush=True)
                commands["a"].put((k, high.export))
                commands["b"].put((k, low.export))
                score = None
                games = 0
                while score is None:
                    if not any(p.is_alive() for p in procs):
                        raise SystemExit("the bot processes stopped")
                    try:
                        message = results.get(timeout=5)
                    except Exception:
                        continue
                    if message[0] == "error":
                        raise SystemExit(f"\nStopped: {message[2]}. Restart the server and the tournament "
                                         f"(this run's logs stay in {args.log_dir}).")  # fmt: skip
                    if message[0] == "battle":
                        games += 1
                        print(f"  Game {games} live: {CLIENT}/{message[2]}", flush=True)
                    elif message[0] == "set" and message[1] == "a" and message[2] == k:
                        score = (message[3], message[4])
                winner = high if score[0] > score[1] else low
                text = f"{max(score)}-{min(score)}"
                rounds[r][m] = (high, low, winner, text)
                print(f"{title}: {winner.label()} wins {text} ({(time.time() - started) / 60:.0f} min in)\n", flush=True)
                k += 1
                state_file.write_text(json.dumps({
                    "event": args.event,
                    "rounds": [[{"higher": h.label(), "lower": l.label(), "winner": w.label() if w else None, "score": s}
                                for h, l, w, s in matches] for matches in rounds],
                }, indent=1), encoding="utf-8")  # fmt: skip
            if r < 2:
                winners = [w for _, _, w, _ in rounds[r]]
                pairs = [(winners[i], winners[i + 1]) for i in range(0, len(winners), 2)]
                rounds[r + 1] = [(min(a, b, key=lambda t: t.seed), max(a, b, key=lambda t: t.seed), None, "") for a, b in pairs]
        champion = rounds[2][0][2]
        print("Final bracket:")
        print_bracket(rounds)
        print(f"\nChampion: {champion.label()} ({champion.core()}), {(time.time() - started) / 60:.0f} min")
    except StopIteration:
        print(f"Stopped after {k} set(s) (--max-sets)")
    finally:
        for role in ("a", "b"):
            commands[role].put(None)
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()


if __name__ == "__main__":
    main()
