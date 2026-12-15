"""
Prints the decision log (decisions.jsonl, written by play.py and arena.py) readably.

Usage (from src/python):

    python show_decisions.py ../../logs/play                       # one line per decision
    python show_decisions.py ../../logs/arena/20261214-160000 --battle 1234 --turn 7
    python show_decisions.py ../../logs/play --battle 1234 --full  # every turn of a battle in full

A path can be a decisions.jsonl file or a folder (searched recursively, e.g. an arena run with a/
and b/). --battle matches any part of the battle tag. A single --turn, or --full, prints everything
the search looked at: the final mix, then per world the opponent's assumed back Pokemon and Stat
Points, both sides' candidates and the payoff table (our win %, two decimals, after one turn).
A "rejected" line means Showdown refused the choice before it (e.g. a move blocked by Imprison,
which it only reveals when tried) and the bot chose again.
"""

import argparse
import json
from pathlib import Path


def read(paths: list[Path]) -> list[tuple[str, dict]]:
    files = []
    for p in paths:
        files += sorted(p.rglob("decisions.jsonl")) if p.is_dir() else [p]
    records = []
    for f in files:
        side = f.parent.name
        with f.open(encoding="utf-8") as lines:
            records += [(side, json.loads(line)) for line in lines if line.strip()]
    return records


def brief(side: str, r: dict) -> str:
    tag = r.get("battle", "?").rsplit("-", 1)[-1]
    if r["kind"] == "team preview":
        return f"[{side}] {tag} team preview: leads {', '.join(r['leads'])}; back {', '.join(r['back'])}"
    if r["kind"] == "result":
        return f"[{side}] {tag} {r['result']} after {r['turns']} turns  {r.get('replay') or ''}"
    if r["kind"] == "rejected":
        return f"[{side}] {tag} turn {r['turn']:>2} Showdown rejected the choice above (chosen again): {r['message']}"
    pos = r.get("position", {})
    return (f"[{side}] {tag} turn {r['turn']:>2} {'(replacement) ' if r['kind'] == 'replacement' else ''}"
            f"{' | '.join(m or '-' for m in pos.get('own', []))}  vs  {' | '.join(m or '-' for m in pos.get('opp', []))}"
            f"  ->  {' | '.join(r['chosen'])}  [{r['how'].split(' (')[0]}]")  # fmt: skip


def full(side: str, r: dict) -> str:
    if r["kind"] in ("team preview", "result", "rejected"):
        return brief(side, r)
    pos = r["position"]
    out = [f"[{side}] {r['battle']} turn {r['turn']} ({r['kind']}), {r['how']}"
           + (f" in {r['seconds']} s" if r.get("seconds") is not None else ""),
           f"  us:   {' | '.join(m or '-' for m in pos['own'])}   ({pos['own_left']} left, side: {', '.join(pos['own_side']) or '-'})",
           f"  them: {' | '.join(m or '-' for m in pos['opp'])}   ({pos['opp_left']} left, side: {', '.join(pos['opp_side']) or '-'})",
           f"  field: {', '.join(pos['field']) or '-'}",
           f"  chosen: {' | '.join(r['chosen'])}"]  # fmt: skip
    if r.get("timer"):
        t = r["timer"]
        out.append(f"  Showdown timer: {t['turn_left']} s this turn, {t['total_left']} s total; planned {t['planned']} s")
    if r.get("effort"):
        e = r["effort"]
        out.append(f"  search effort: {e['worlds_drawn']} worlds drawn ({e['worlds']} distinct), {e['simulations']} simulated turns")
    if r.get("model"):
        for slot in ("a", "b"):
            out.append(f"  network, slot {slot}: " + ", ".join(f"{label} {p:.2f}" for label, p in r["model"][slot]))
    search = r.get("search")
    if search:
        out.append("  final mix (weight, mean win % after one turn):")
        for label, weight, value in search["mix"][:10]:
            out.append(f"    {weight:5.2f} {'' if value is None else f'{100 * value:6.2f}'}  {label}")
        for k, w in enumerate(search["worlds"], start=1):
            out.append(f"  world {k} (drawn {w.get('weight', 1)}x): win % now {100 * w['value_before']:.2f}; their back line {', '.join(w['opp_back'])}")
            out.append("    their Stat Points (HP/Atk/Def/SpA/SpD/Spe): "
                       + "; ".join(f"{name} {sp}" for name, sp in w["opp_stat_points"].items()))  # fmt: skip
            out.append("    their candidates (network prior):")
            for j, (label, prior) in enumerate(w["opp"], start=1):
                out.append(f"      c{j}  {prior:.2f}  {label}")
            out.append("    our candidates: prior, solved strategy | our win % after one turn vs c1, c2, ... | option")
            for (label, prior), strat, row in zip(w["own"], w["strategy"], w["payoff"]):
                out.append(f"      {prior:.2f} {strat:5.2f} | " + " ".join(f"{100 * v:6.2f}" for v in row) + f" | {label}")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="Print Destiny Knot decision logs")
    parser.add_argument("paths", type=Path, nargs="+", help="decisions.jsonl files or folders")
    parser.add_argument("--battle", help="part of the battle tag")
    parser.add_argument("--turn", type=int, help="only this turn (printed in full)")
    parser.add_argument("--full", action="store_true", help="print every decision in full")
    args = parser.parse_args()

    records = read(args.paths)
    if args.battle:
        records = [(s, r) for s, r in records if args.battle in r.get("battle", "")]
    if args.turn is not None:
        records = [(s, r) for s, r in records if r.get("turn") == args.turn]
    detailed = args.full or args.turn is not None
    for side, r in records:
        print(full(side, r) if detailed else brief(side, r))
        if detailed:
            print()
    if not records:
        print("no matching decisions")


if __name__ == "__main__":
    main()
