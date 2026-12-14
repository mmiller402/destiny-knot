"""
Downloads real tournament teams with full sets (including Stat Points) for the bot and the arena.
Only teams with Stat Points on all six Pokemon are kept, duplicates are dropped, and every team is
checked with Showdown's team validator (src/node/validate_teams.js).

Sources (--source):
- metavgc (default): MetaVGC's team database (https://metavgc.com), mostly Limitless online
  tournaments (the full team lists players submitted); only teams placing in the top
  --max-placement are kept.
- vgcmulticalc: VGC Multi Calc's team list (https://vgcmulticalc.com/teams/, collected by
  VGCPastes); only the few teams published with their Stat Points.

Usage (from src/python):

    python fetch_teams.py                          # MetaVGC Reg M-C top 8 -> data/teams/metavgc-m-c/
    python fetch_teams.py --source vgcmulticalc    # -> data/teams/vgcmulticalc-m-c/
    python fetch_teams.py --regulation m-d --format gen9championsvgc2026regmdbo3

Each output folder has one Showdown export per team (<id>.txt) and index.json (event, placement,
source page per team).
"""

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from poke_env.data import to_id_str

from embed_state import MEGA_STONES, POKEDEX

REPO = Path(__file__).resolve().parents[2]
VALIDATOR = REPO / "src" / "node" / "validate_teams.js"
METAVGC = "https://metavgc.com"
VGCMULTICALC = "https://vgcmulticalc.com"
STAT_LABELS = {"hp": "HP", "atk": "Atk", "def": "Def", "spa": "SpA", "spd": "SpD", "spe": "Spe"}
MEGA_BASE_FORMS = {"floettemega": "Floette-Eternal"}  # Megas whose stone only works on a non-default form
ONLY_FORMS = {"floette": "Floette-Eternal"}  # species listed by their base name whose only legal form differs
HEADERS = {"User-Agent": "destiny-knot-teams", "Content-Type": "application/json"}


def request_json(url: str, body: dict | None = None, attempts: int = 4):
    """GET (or POST `body`) and parse JSON, retrying after a pause on errors and cut-off replies."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=data, headers=HEADERS, method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except (OSError, ValueError) as e:  # network errors, HTTP errors, truncated JSON
            if attempt == attempts - 1:
                raise
            print(f"  request failed ({e!r:.100}); retrying in {10 * (attempt + 1)} s")
            time.sleep(10 * (attempt + 1))


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", text)[:80]


def team_species(mon: dict) -> str:
    """The species to put in a team for a MetaVGC Pokemon: Mega forms become the form that holds
    the stone (Garchomp-Mega-Z -> Garchomp, Meowstic-F-Mega -> Meowstic-F, Floette-Mega ->
    Floette-Eternal)."""
    for name in (mon.get("slug"), mon.get("showdownName"), mon.get("name")):
        entry = POKEDEX.get(to_id_str(name or ""))
        forme = (entry or {}).get("forme") or ""
        if entry is None or not entry.get("requiredItem") or "Mega" not in forme:
            continue
        if to_id_str(entry["name"]) in MEGA_BASE_FORMS:
            return MEGA_BASE_FORMS[to_id_str(entry["name"])]
        before = forme.split("Mega")[0].rstrip("-")  # "F" in "F-Mega", "" in "Mega-Y"
        return entry["baseSpecies"] if before in ("", "M") else f"{entry['baseSpecies']}-{before}"
    name = mon.get("showdownName") or mon["name"]
    return ONLY_FORMS.get(to_id_str(name), name)


def metavgc_export(team: dict) -> str | None:
    """A Showdown export of a MetaVGC team, or None unless all six Pokemon have Stat Points."""
    mons = team.get("pokemon") or []
    if len(mons) != 6:
        return None
    blocks = []
    for mon in mons:
        evs = {k: int(v or 0) for k, v in (mon.get("evs") or {}).items() if k in STAT_LABELS}
        if sum(evs.values()) <= 0 or not mon.get("nature") or not mon.get("moves") or not mon.get("ability"):
            return None
        species = team_species(mon)
        ability = mon.get("ability") or ""  # the player's ability (also for Megas: the one before Mega Evolving)
        lines = [f"{species} @ {mon['item']}" if mon.get("item") else species, f"Ability: {ability}", "Level: 50",
                 "EVs: " + " / ".join(f"{v} {STAT_LABELS[k]}" for k, v in evs.items() if v), f"{mon['nature']} Nature"]  # fmt: skip
        lines += [f"- {move}" for move in mon["moves"]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def from_metavgc(regulation: str, max_placement: int) -> list[tuple[str, str, dict]]:
    """(id, export, description) for top-placing teams with full Stat Points."""
    reg = f"pokemonchampions-reg{regulation.split('-')[-1]}"
    found, offset, total = [], 0, None
    while total is None or offset < total:
        page = request_json(f"{METAVGC}/api/vgc/teams?locale=en", {"regulation": reg, "limit": 200, "offset": offset})
        total = page["total"]
        for team in page["data"]:
            if not team.get("placementNum") or team["placementNum"] > max_placement:
                continue
            export = metavgc_export(team)
            if export is None:
                continue
            found.append((safe_id(team["id"]), export, {
                "description": team.get("title", ""), "date": (team.get("tournamentDate") or "")[:10],
                "record": team.get("record"), "url": f"{METAVGC}/teams/{team.get('publicId', '')}",
                "paste": team.get("pokepaste"),
            }))  # fmt: skip
        offset += len(page["data"]) or 200
        print(f"\r{min(offset, total):,} / {total:,} teams read, {len(found):,} kept", end="", flush=True)
        time.sleep(1.0)
    print()
    return found


def from_vgcmulticalc(regulation: str) -> list[tuple[str, str, dict]]:
    index = request_json(f"{VGCMULTICALC}/api/teams/index/{regulation}.json")
    listed = [t for t in index if t.get("hasSps")]
    print(f"{len(index)} teams listed, {len(listed)} with Stat Points")
    found = []
    for entry in listed:
        team_id = safe_id(entry["pasteId"])
        paste = request_json(f"{VGCMULTICALC}/api/pastes/{team_id}")
        export = paste["showdown"].replace("\r\n", "\n").strip() + "\n"
        found.append((team_id, export, {"description": entry["description"], "date": entry.get("date", "")[:10],
                                        "url": f"{VGCMULTICALC}/paste/{team_id}"}))  # fmt: skip
        time.sleep(0.5)
    return found


def _legal_abilities(species: str) -> set[str]:
    entry = POKEDEX.get(to_id_str(species))
    return {to_id_str(a) for a in entry["abilities"].values()} if entry else set()


def fix_mega_abilities(exports: list[str]) -> tuple[list[str], int]:
    """Many MetaVGC sets holding a Mega Stone list the Mega's ability (Salamence with Aerilate):
    Showdown's validator accepts it, but the Pokemon would then have it before Mega Evolving. Those
    get the ability their species most often has in these teams (Salamence: Intimidate), or its
    first ability. Returns the fixed exports and how many Pokemon were changed."""
    counts: dict[str, dict[str, int]] = {}
    parsed = []
    for export in exports:
        blocks = [block.split("\n") for block in export.strip().split("\n\n")]
        parsed.append(blocks)
        for lines in blocks:
            species = lines[0].split(" @ ")[0]
            ability = lines[1][len("Ability: "):]
            if to_id_str(ability) in _legal_abilities(species):
                by_species = counts.setdefault(species, {})
                by_species[ability] = by_species.get(ability, 0) + 1
    fixed, changed = [], 0
    for blocks in parsed:
        for lines in blocks:
            species, _, item = lines[0].partition(" @ ")
            legal = _legal_abilities(species)
            if to_id_str(item) in MEGA_STONES and legal and to_id_str(lines[1][len("Ability: "):]) not in legal:
                common = counts.get(species)
                first = POKEDEX[to_id_str(species)]["abilities"]["0"]
                lines[1] = "Ability: " + (max(common, key=common.get) if common else first)
                changed += 1
        fixed.append("\n\n".join("\n".join(lines) for lines in blocks) + "\n")
    return fixed, changed


def validate(exports: list[str], fmt: str) -> list[list[str]]:
    result = subprocess.run(["node", str(VALIDATOR), fmt], input=json.dumps(exports), capture_output=True,
                            text=True, encoding="utf-8", check=True)  # fmt: skip
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description="Download tournament teams with Stat Points")
    parser.add_argument("--source", choices=["metavgc", "vgcmulticalc"], default="metavgc")
    parser.add_argument("--regulation", default="m-c", help="regulation (m-a, m-b, m-c, m-d, ...)")
    parser.add_argument("--format", default="gen9championsvgc2026regmcbo3", help="Showdown format to validate against")
    parser.add_argument("--max-placement", type=int, default=8, help="metavgc: worst placement kept")
    parser.add_argument("--out", type=Path, default=None, help="default: data/teams/<source>-<regulation>/")
    args = parser.parse_args()

    if args.source == "metavgc":
        found = from_metavgc(args.regulation, args.max_placement)
    else:
        found = from_vgcmulticalc(args.regulation)
    seen, unique = set(), []
    for team_id, export, info in found:
        digest = hashlib.sha1(export.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append((team_id, export, info))
    print(f"{len(unique):,} distinct teams ({len(found) - len(unique):,} duplicates)")
    exports, changed = fix_mega_abilities([e for _, e, _ in unique])
    unique = [(team_id, export, info) for (team_id, _, info), export in zip(unique, exports)]
    print(f"{changed:,} Mega Stone holders listed with their Mega's ability were given their own; validating")

    out = args.out or REPO / "data" / "teams" / f"{args.source}-{args.regulation}"
    out.mkdir(parents=True, exist_ok=True)
    index, problems = {}, {}
    for (team_id, export, info), errors in zip(unique, validate([e for _, e, _ in unique], args.format)):
        if errors:
            first = errors[0]
            problems[first] = problems.get(first, 0) + 1
            continue
        (out / f"{team_id}.txt").write_text(export, encoding="utf-8")
        index[team_id] = info
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"{len(index):,} legal teams -> {out} ({len(unique) - len(index):,} failed validation)")
    for reason, n in sorted(problems.items(), key=lambda x: -x[1])[:8]:
        print(f"   {n} x {reason[:150]}")


if __name__ == "__main__":
    main()
