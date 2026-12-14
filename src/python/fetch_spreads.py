"""
Builds the opponent Stat Point table the search samples from (data/spreads/<format>.json), from
Smogon's monthly usage statistics (https://www.smogon.com/stats/, the "chaos" files). Re-run it
monthly, and when the regulation changes.

Usage (from src/python):

    python fetch_spreads.py                                         # Reg M-C Bo3, 1630+, last 2 months
    python fetch_spreads.py --format gen9championsvgc2026regmdbo3   # another format

For every (species, nature) the spreads are summed over the months; pairs seen on fewer than
--min-count teams are left out (the search then uses the heuristic spread), and only the most used
spreads covering --coverage of a pair's usage are kept.
"""

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from poke_env.data import to_id_str

from spreads import SPREADS_DIR

STATS_URL = "https://www.smogon.com/stats/"
MAX_SP, MAX_TOTAL = 32, 66


def get(url: str) -> bytes | None:
    request = urllib.request.Request(url, headers={"User-Agent": "destiny-knot-spreads"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def latest_months(fmt: str, cutoff: int, n: int) -> list[tuple[str, dict]]:
    """The newest `n` months that have stats for this format, newest first."""
    index = get(STATS_URL).decode("utf-8")
    months = sorted(set(re.findall(r'href="(\d{4}-\d{2})/"', index)), reverse=True)
    found = []
    for month in months:
        raw = get(f"{STATS_URL}{month}/chaos/{fmt}-{cutoff}.json")
        if raw is None:
            continue
        found.append((month, json.loads(raw)))
        print(f"{month}: {found[-1][1]['info']['number of battles']:,} battles")
        if len(found) == n:
            break
    return found


def parse_spread(key: str) -> tuple[str, tuple[int, ...]] | None:
    """"Adamant:2/32/0/0/0/32" -> ("adamant", (2, 32, 0, 0, 0, 32)), or None if it isn't legal."""
    try:
        nature, points = key.split(":")
        spread = tuple(int(x) for x in points.split("/"))
    except ValueError:
        return None
    if len(spread) != 6 or min(spread) < 0 or max(spread) > MAX_SP or sum(spread) > MAX_TOTAL:
        return None
    return to_id_str(nature), spread


def build_table(stats: list[dict], min_count: int, coverage: float) -> tuple[dict, int]:
    raw_counts: dict[str, float] = {}
    weights: dict[str, dict[str, dict[tuple, float]]] = {}
    for data in stats:
        for name, mon in data["data"].items():
            species = to_id_str(name)
            raw_counts[species] = raw_counts.get(species, 0) + mon["Raw count"]
            by_nature = weights.setdefault(species, {})
            for key, w in mon["Spreads"].items():
                parsed = parse_spread(key)
                if parsed is not None and w > 0:
                    nature, spread = parsed
                    by_nature.setdefault(nature, {})
                    by_nature[nature][spread] = by_nature[nature].get(spread, 0) + w
    table, dropped = {}, 0
    for species, by_nature in weights.items():
        total = sum(sum(s.values()) for s in by_nature.values())
        for nature, spreads in by_nature.items():
            mass = sum(spreads.values())
            count = raw_counts[species] * mass / total  # teams with this species and nature
            if count < min_count:
                dropped += 1
                continue
            kept, covered = [], 0.0
            for spread, w in sorted(spreads.items(), key=lambda x: -x[1]):
                kept.append((spread, w))
                covered += w
                if covered >= coverage * mass:
                    break
            table.setdefault(species, {})[nature] = {
                "count": round(count),
                "spreads": [list(s) for s, _ in kept],
                "weights": [round(w / covered, 6) for _, w in kept],
            }
    return table, dropped


def main():
    parser = argparse.ArgumentParser(description="Build the opponent Stat Point table from Smogon usage stats")
    parser.add_argument("--format", default="gen9championsvgc2026regmcbo3")
    parser.add_argument("--cutoff", type=int, default=1630, choices=[0, 1500, 1630, 1760], help="rating cutoff")
    parser.add_argument("--months", type=int, default=2, help="newest months to combine")
    parser.add_argument("--min-count", type=int, default=200, help="teams needed per (species, nature)")
    parser.add_argument("--coverage", type=float, default=0.9, help="share of a pair's usage the kept spreads cover")
    parser.add_argument("--out", type=Path, default=None, help="default: data/spreads/<format>.json")
    args = parser.parse_args()

    stats = latest_months(args.format, args.cutoff, args.months)
    if not stats:
        raise SystemExit(f"Smogon has no stats for {args.format} at cutoff {args.cutoff}")
    table, dropped = build_table([data for _, data in stats], args.min_count, args.coverage)
    out = args.out or SPREADS_DIR / f"{args.format}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "format": args.format, "cutoff": args.cutoff, "months": [month for month, _ in stats],
        "min_count": args.min_count, "coverage": args.coverage, "created": time.strftime("%Y-%m-%d"),
        "species": table,
    }  # fmt: skip
    out.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    pairs = sum(len(n) for n in table.values())
    spreads = sum(len(e["spreads"]) for n in table.values() for e in n.values())
    print(f"{len(table)} species, {pairs} species / nature pairs ({spreads:,} spreads); "
          f"{dropped} rarer pairs left to the heuristic -> {out}")  # fmt: skip


if __name__ == "__main__":
    main()
