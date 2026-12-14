"""
The opponent's hidden Stat Points for the search.

Open team sheets show species, item, ability, moves and nature but not Stat Points. The search
samples a spread for each opponent Pokemon in each world from `data/spreads/<format>.json`
(built by `fetch_spreads.py` from Smogon's usage statistics), keyed by species (the Mega form when
the item is its Mega Stone) and nature. Pokemon / natures without enough data use
`heuristic_spread`.
"""

import json
import logging
from pathlib import Path

import numpy as np

from embed_state import STATS

log = logging.getLogger("destiny_knot.search")
REPO = Path(__file__).resolve().parents[2]
SPREADS_DIR = REPO / "data" / "spreads"


def heuristic_spread(sheet: dict) -> dict[str, int]:
    """Assumed Stat Points for an opponent Pokemon (66 total, max 32 per stat): 32 in the stat its
    nature raises (the higher attacking stat for a neutral nature), 32 in Speed if it is reasonably
    fast (base 80+) and Speed isn't already maxed, otherwise in HP; the last 2 in the first of HP,
    Defense, Special Defense that isn't maxed."""
    base, mult = sheet["base_stats"], sheet["nature_multipliers"]
    raised = [s for s in STATS[1:] if mult.get(s, 1) > 1]
    plus = raised[0] if raised else ("atk" if base["atk"] >= base["spa"] else "spa")
    second = "spe" if plus != "spe" and base["spe"] >= 80 else "hp"
    spread = {s: 0 for s in STATS}
    spread[plus] += 32
    spread[second] = min(32, spread[second] + 32)
    spread[next(s for s in ("hp", "def", "spd") if spread[s] < 32)] += 2
    return spread


class SpreadTable:
    """Spreads seen on the ladder per (species id, nature id), with their usage weights."""

    def __init__(self, data: dict | None = None):
        self.info = {k: v for k, v in (data or {}).items() if k != "species"}
        self.entries: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for species, natures in (data or {}).get("species", {}).items():
            for nature, entry in natures.items():
                weights = np.asarray(entry["weights"], dtype=float)
                self.entries[(species, nature)] = (np.asarray(entry["spreads"], dtype=int), weights / weights.sum())

    @classmethod
    def load(cls, fmt: str, directory: Path = SPREADS_DIR) -> "SpreadTable":
        path = directory / f"{fmt}.json"
        if not path.exists():
            log.warning("no spread table at %s (run fetch_spreads.py); opponent Stat Points use the heuristic", path)
            return cls()
        table = cls(json.loads(path.read_text(encoding="utf-8")))
        log.info("spread table %s: %d species / nature pairs, months %s", path.name, len(table.entries),
                 ", ".join(table.info.get("months", [])))  # fmt: skip
        return table

    def __len__(self) -> int:
        return len(self.entries)

    def entry(self, sheet: dict) -> tuple[np.ndarray, np.ndarray] | None:
        """The spreads and probabilities for a team-sheet entry (its Mega form's first), if known."""
        nature = sheet.get("nature")
        if not nature:
            return None
        mega = sheet.get("mega")
        for species in ([mega["species"]] if mega else []) + [sheet["species"]]:
            found = self.entries.get((species, nature))
            if found is not None:
                return found
        return None

    def sample(self, sheet: dict, rng: np.random.Generator) -> dict[str, int]:
        """A spread drawn in proportion to usage, or the heuristic spread when there's no data."""
        found = self.entry(sheet)
        if found is None:
            return heuristic_spread(sheet)
        spreads, p = found
        return dict(zip(STATS, (int(x) for x in spreads[rng.choice(len(p), p=p)])))
