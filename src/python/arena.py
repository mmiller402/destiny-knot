"""
Arena: two bot configurations play best-of-3 sets against each other on the local Showdown server,
to measure whether one setting (search on or off, search time, checkpoint) is stronger than another.

Usage (from src/python, with the local server running on port 8000):

    python arena.py --a matrix --b none --sets 20
    python arena.py --a matrix --b matrix --a-time 10 --b-time 3 --sets 20
    python arena.py --a matrix --b matrix --b-checkpoint ../../models/other.pt --teams ../../teams/a.txt ../../teams/b.txt

Each side runs in its own process (its own simulator workers and model), so the two searches don't
share a Python interpreter. With two team files the teams swap sides every set, so neither
configuration keeps the better team. Results are reported from side A's point of view.
"""

import argparse
import asyncio
import logging
import math
import multiprocessing as mp
import random
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODES = ("none", "matrix")


@dataclass
class Side:
    role: str  # "a" (accepts challenges) or "b" (sends them)
    username: str
    opponent: str
    mode: str
    checkpoint: Path
    search_time: float
    workers: int
    seed: int


def team_for(teams: list[str], role: str, k: int) -> str:
    """A uses team k mod n in set k, B the next one, so the teams alternate sides."""
    return teams[(k + (role == "b")) % len(teams)]


def run_side(side: Side, teams: list[str], args, barrier, results):
    import torch

    from checkpoint import load_checkpoint
    from play import DestinyKnotPlayer
    from poke_env import AccountConfiguration, LocalhostServerConfiguration
    from search import SearchConfig

    torch.set_num_threads(args.torch_threads)
    logging.basicConfig(level=logging.WARNING, format=f"[{side.role}] %(asctime)s %(levelname)s %(message)s")
    counts = {"searched": 0, "fallback": 0, "reasons": {}}

    class Count(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "search ->" in msg:
                counts["searched"] += 1
            elif "failed" in msg:
                counts["fallback"] += 1
                reason = repr(record.exc_info[1])[:600] if record.exc_info else msg[:200]
                counts["reasons"][reason] = counts["reasons"].get(reason, 0) + 1

    bot_log = logging.getLogger("destiny_knot")
    bot_log.setLevel(logging.INFO)
    bot_log.addHandler(Count())
    bot_log.propagate = False  # keep the per-move lines out of the arena's output

    model = load_checkpoint(side.checkpoint)
    search = None if side.mode == "none" else SearchConfig(time_budget=side.search_time)
    player = DestinyKnotPlayer(
        model, args.rating, seed=side.seed, search_config=search, sim_workers=side.workers if search else 0,
        account_configuration=AccountConfiguration(side.username, None), battle_format=args.format,
        team=team_for(teams, side.role, 0), server_configuration=LocalhostServerConfiguration,
        accept_open_team_sheet=True, max_concurrent_battles=1, log_level=logging.WARNING,
    )  # fmt: skip

    async def main():
        await player.ps_client.wait_for_login()
        loop = asyncio.get_running_loop()
        for k in range(args.sets):
            player.update_team(team_for(teams, side.role, k))
            await loop.run_in_executor(None, barrier.wait)  # both sides ready for set k
            won, lost = player.n_won_battles, player.n_lost_battles
            if side.role == "a":
                await asyncio.wait_for(player.accept_challenges(side.opponent, 1), args.set_timeout)
            else:
                await asyncio.sleep(1.0)  # let A start listening
                await asyncio.wait_for(player.send_challenges(side.opponent, 1), args.set_timeout)
            results.put((side.role, k, player.n_won_battles - won, player.n_lost_battles - lost, dict(counts)))

    try:
        asyncio.run(main())
    finally:
        if player.search is not None:
            player.search.pool.close()


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    parser = argparse.ArgumentParser(description="Play two Destiny Knot configurations against each other")
    parser.add_argument("--a", choices=MODES, required=True, help="side A: matrix (search) or none (model only)")
    parser.add_argument("--b", choices=MODES, required=True, help="side B: matrix (search) or none (model only)")
    parser.add_argument("--a-checkpoint", type=Path, default=REPO / "models" / "destiny_knot.pt")
    parser.add_argument("--b-checkpoint", type=Path, default=REPO / "models" / "destiny_knot.pt")
    parser.add_argument("--search-time", type=float, default=10.0, help="seconds per decision (both sides)")
    parser.add_argument("--a-time", type=float, default=None, help="side A's seconds per decision (overrides --search-time)")
    parser.add_argument("--b-time", type=float, default=None, help="side B's seconds per decision (overrides --search-time)")
    parser.add_argument("--sets", type=int, default=10, help="best-of-3 sets to play")
    parser.add_argument("--teams", type=Path, nargs="+", default=[REPO / "teams" / "test_team.txt"],
                        help="one team file (mirror matches) or several (alternating sides every set)")
    parser.add_argument("--workers", type=int, default=4, help="simulator processes per side")
    parser.add_argument("--torch-threads", type=int, default=4, help="PyTorch threads per side")
    parser.add_argument("--format", default="gen9championsvgc2026regmcbo3")
    parser.add_argument("--rating", type=float, default=1600.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set-timeout", type=float, default=3600.0, help="seconds before a set counts as stuck")
    args = parser.parse_args()

    teams = [path.read_text(encoding="utf-8") for path in args.teams]
    tag = random.Random().randrange(10_000)
    names = {"a": f"dkarenaa{tag}", "b": f"dkarenab{tag}"}
    sides = [
        Side("a", names["a"], names["b"], args.a, args.a_checkpoint, args.a_time or args.search_time, args.workers, args.seed),
        Side("b", names["b"], names["a"], args.b, args.b_checkpoint, args.b_time or args.search_time, args.workers, args.seed + 1),
    ]  # fmt: skip
    label = {s.role: f"{s.mode}" + (f" {s.search_time:g}s" if s.mode != "none" else "") + f" ({s.checkpoint.name})" for s in sides}
    print(f"A: {label['a']}\nB: {label['b']}\n{args.sets} best-of-3 sets, teams: {', '.join(p.name for p in args.teams)}")

    ctx = mp.get_context("spawn")
    barrier, results = ctx.Barrier(2), ctx.Queue()
    procs = [ctx.Process(target=run_side, args=(s, teams, args, barrier, results), daemon=True) for s in sides]
    for p in procs:
        p.start()

    started = time.time()
    sets = {"a": 0, "b": 0}
    games = {"a": 0, "b": 0}
    stats = {}
    reported = 0
    try:
        while reported < args.sets:
            if not any(p.is_alive() for p in procs) and results.empty():
                print("Both sides stopped early")
                break
            try:
                role, k, won, lost, counts = results.get(timeout=5)
            except Exception:
                continue
            stats[role] = counts
            if role != "a":
                continue
            reported += 1
            games["a"] += won
            games["b"] += lost
            winner = "a" if won > lost else "b"
            sets[winner] += 1
            team = args.teams[k % len(args.teams)].name
            print(f"set {k + 1}/{args.sets}: {'A' if winner == 'a' else 'B'} wins {max(won, lost)}-{min(won, lost)} "
                  f"(A had {team}) | sets A {sets['a']}-{sets['b']} B, games A {games['a']}-{games['b']} B "
                  f"| {(time.time() - started) / 60:.0f} min", flush=True)  # fmt: skip
    finally:
        deadline = time.time() + 30  # B's last report
        while "b" not in stats and time.time() < deadline and any(p.is_alive() for p in procs):
            try:
                role, _, _, _, counts = results.get(timeout=2)
                stats[role] = counts
            except Exception:
                pass
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()

    n_games = games["a"] + games["b"]
    if n_games:
        lo, hi = wilson(games["a"], n_games)
        print(f"\nA ({label['a']}) vs B ({label['b']})")
        print(f"sets: A {sets['a']}-{sets['b']} B")
        print(f"games: A {games['a']}-{games['b']} B, A wins {games['a'] / n_games:.0%} (95% interval {lo:.0%}-{hi:.0%})")
    for role in ("a", "b"):
        if role in stats:
            print(f"{role.upper()}: {stats[role]['searched']} searched decisions, {stats[role]['fallback']} fallbacks to the model")
            for reason, n in sorted(stats[role]["reasons"].items(), key=lambda x: -x[1])[:5]:
                print(f"   {n} x {reason}")


if __name__ == "__main__":
    main()
