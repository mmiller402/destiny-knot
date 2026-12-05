"""
Integer codes for every categorical value stored in the NumPy dataset.

Each vocabulary is a list of names; a name's code is its index. Codes 0 and 1 are
reserved in every vocabulary: 0 = none / padding, 1 = unknown. Vocabularies come from
the full Showdown / poke-env Gen 9 data (not from the replays), so codes stay stable
as more replays are converted. A copy of every vocabulary is saved with each dataset.
"""

import json
from pathlib import Path

import numpy as np
from poke_env.battle import Effect, Field, PokemonType, SideCondition, Weather
from poke_env.data import GenData

GAME_DATA_PATH = Path(__file__).resolve().parent / "game_data"
NONE, UNKNOWN = 0, 1
RESERVED = ["<none>", "<unknown>"]


class Vocab:
    def __init__(self, name: str, names: list[str]):
        if len(set(names)) != len(names):
            raise ValueError(f"vocabulary {name} has duplicate names")
        self.name = name
        self.names = RESERVED + [n for n in names if n not in RESERVED]
        self._codes = {n: i for i, n in enumerate(self.names)}

    def __len__(self) -> int:
        return len(self.names)

    def code(self, value: str | None) -> int:
        """Code for a name; None means 'none'. An unexpected name raises KeyError so a
        vocabulary gap is never silently stored as 'unknown'."""
        if value is None or value == "":
            return NONE
        return self._codes[value]

    def __contains__(self, value: str) -> bool:
        return value in self._codes


# Fixed label vocabularies used by the converter
ACTION_KINDS = ["move", "switch", "hidden", "forced", "no_decision", "forfeit"]
ACTION_REASONS = [
    # set by the converter
    "fainted_before_acting", "battle_ended", "removed_before_acting", "encore_replaced_choice",
    "confusion", "recharge", "two_turn_move", "locked_move", "commander", "unknown",
    # |cant| reasons from Showdown logs
    "flinch", "slp", "frz", "par", "Disable", "move: Taunt", "move: Throat Chop", "move: Heal Block",
    "move: Imprison", "ability: Armor Tail", "ability: Queenly Majesty", "ability: Dazzling",
    "Attract", "Focus Punch", "nopp", "move: Gravity", "ability: Truant", "Sky Drop", "other",
]  # fmt: skip
POSITIONS = ["active_a", "active_b", "bench", "fainted", "not_brought", "unknown"]
BROUGHT = ["yes", "no", "unknown"]
DECISION_TYPES = ["turn", "force_switch", "opponent_force_switch"]  # append only: codes must stay stable
ENDED_BY = ["faint", "forfeit", "timeout"]
SIDES = ["self", "opponent"]
GENDERS = ["male", "female", "neutral"]
STATUSES = ["brn", "par", "psn", "tox", "slp", "frz", "fnt"]
# Showdown formats in the dataset; append only so codes stay stable
FORMATS = [
    "gen9championsvgc2026regmabo3",
    "gen9championsvgc2026regmbbo3",
    "gen9championsvgc2026regmcbo3",
]


def _showdown_ids() -> dict[str, list[str]]:
    with open(GAME_DATA_PATH / "showdown_ids.json", encoding="utf-8") as f:
        return json.load(f)


def build_vocabs() -> dict[str, Vocab]:
    gen = GenData.from_gen(9)
    ids = _showdown_ids()
    terrains = [f for f in Field if f.is_terrain]
    return {
        v.name: v
        for v in [
            Vocab("species", sorted(gen.pokedex)),
            Vocab("moves", sorted(gen.moves)),
            Vocab("items", ids["items"]),
            Vocab("abilities", ids["abilities"]),
            Vocab("types", [t.name.lower() for t in PokemonType]),
            Vocab("natures", sorted(gen.natures)),
            Vocab("genders", GENDERS),
            Vocab("statuses", STATUSES),
            Vocab("effects", [e.name.lower() for e in Effect]),
            Vocab("side_conditions", [c.name.lower() for c in SideCondition]),
            Vocab("field_effects", [f.name.lower() for f in Field if f not in terrains]),
            Vocab("terrains", [f.name.lower() for f in terrains]),
            Vocab("weathers", [w.name.lower() for w in Weather]),
            Vocab("action_kinds", ACTION_KINDS),
            Vocab("action_reasons", ACTION_REASONS),
            Vocab("positions", POSITIONS),
            Vocab("brought", BROUGHT),
            Vocab("decision_types", DECISION_TYPES),
            Vocab("ended_by", ENDED_BY),
            Vocab("sides", SIDES),
            Vocab("formats", FORMATS),
        ]
    }


def save_vocabs(vocabs: dict[str, Vocab], directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for name, vocab in vocabs.items():
        np.save(directory / f"{name}.npy", np.array(vocab.names, dtype=str))


def load_vocabs(directory: Path) -> dict[str, Vocab]:
    vocabs = {}
    for path in sorted(directory.glob("*.npy")):
        names = [str(n) for n in np.load(path)]
        vocabs[path.stem] = Vocab(path.stem, names[len(RESERVED) :])
    return vocabs
