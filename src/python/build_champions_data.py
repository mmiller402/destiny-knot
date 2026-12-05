"""
Builds game data files from Pokemon Showdown's source:
- src/python/game_data/champions_move_overrides.json from the Champions mod
  (data/mods/champions/moves.ts)
- src/python/game_data/showdown_ids.json: every item and ability ID in Showdown's data
  (data/items.ts, data/abilities.ts), used for the dataset's ID codes (poke-env has no
  item/ability lists)

poke-env ships standard Gen 9 move data; the Champions format changes some moves
(base power, PP, accuracy, flags, secondary effects, ...). This script keeps only the
data fields of each override (functions are code, not data) so embed_state.py can
apply them on top of poke-env's table.

Usage: python build_champions_data.py [showdown_dir]
showdown_dir holds items.ts, abilities.ts and champions/moves.ts; the files are
downloaded from Showdown's GitHub when no directory is given.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

SHOWDOWN_DATA_URL = "https://raw.githubusercontent.com/smogon/pokemon-showdown/master/data/"
SOURCES = {"moves": "mods/champions/moves.ts", "items": "items.ts", "abilities": "abilities.ts"}
LOCAL_NAMES = {"moves": "champions/moves.ts", "items": "items.ts", "abilities": "abilities.ts"}
GAME_DATA = Path(__file__).resolve().parent / "game_data"
OUT_PATH = GAME_DATA / "champions_move_overrides.json"
IDS_PATH = GAME_DATA / "showdown_ids.json"

UNDEFINED = object()  # 'key: undefined' means "remove this field from the base move"


class _Parser:
    """Minimal parser for the object literals in Showdown's TypeScript data files.
    Function members (`onHit(...) {...}`) are skipped; everything else is kept."""

    def __init__(self, text: str):
        self.text = text
        self.i = 0

    def _skip(self):
        while self.i < len(self.text):
            if self.text.startswith("//", self.i):
                self.i = self.text.index("\n", self.i)
            elif self.text[self.i] in " \t\r\n,":
                self.i += 1
            else:
                break

    def _skip_balanced(self, open_char: str, close_char: str):
        depth = 0
        while True:
            ch = self.text[self.i]
            if ch in "'\"`":
                self._string()
                continue
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    self.i += 1
                    return
            self.i += 1

    def _string(self) -> str:
        quote = self.text[self.i]
        end = self.i + 1
        while self.text[end] != quote:
            end += 2 if self.text[end] == "\\" else 1
        value = self.text[self.i + 1 : end]
        self.i = end + 1
        return value

    def parse_object(self) -> dict:
        assert self.text[self.i] == "{"
        self.i += 1
        result = {}
        while True:
            self._skip()
            if self.text[self.i] == "}":
                self.i += 1
                return result
            key = re.match(r"['\"]?(\w+)['\"]?", self.text[self.i :]).group(1)
            self.i += len(re.match(r"['\"]?\w+['\"]?", self.text[self.i :]).group(0))
            self._skip()
            if self.text[self.i] == "(":  # method: skip arguments and body
                self._skip_balanced("(", ")")
                self._skip()
                self._skip_balanced("{", "}")
                continue
            assert self.text[self.i] == ":", self.text[self.i : self.i + 40]
            self.i += 1
            self._skip()
            value = self.parse_value()
            if value is not _SKIP:
                result[key] = value

    def parse_value(self):
        ch = self.text[self.i]
        if ch == "{":
            return self.parse_object()
        if ch == "[":
            self.i += 1
            items = []
            while True:
                self._skip()
                if self.text[self.i] == "]":
                    self.i += 1
                    return items
                items.append(self.parse_value())
        if ch in "'\"":
            return self._string()
        match = re.match(r"(-?\d+(?:\.\d+)?)|(true|false|null|undefined)|(function|\(|\w+\s*=>)", self.text[self.i :])
        if match and match.group(1):
            self.i += len(match.group(1))
            number = float(match.group(1))
            return int(number) if number.is_integer() else number
        if match and match.group(2):
            self.i += len(match.group(2))
            return {"true": True, "false": False, "null": None, "undefined": UNDEFINED}[match.group(2)]
        # Anything else (arrow functions, expressions) is code: skip to the end of the value
        depth = 0
        while True:
            ch = self.text[self.i]
            if ch in "({[":
                depth += 1
            elif ch in ")}]":
                if depth == 0:
                    return _SKIP
                depth -= 1
            elif ch == "," and depth == 0:
                return _SKIP
            self.i += 1


_SKIP = object()


def _is_event_hook(key: str) -> bool:
    return key.startswith("on") and key[2:3].isupper()


def _clean(value):
    """Converts parsed values to JSON: 'undefined' becomes {"__remove__": true}, event
    hooks are dropped, and sub-objects left with nothing but 'inherit' are dropped."""
    if value is UNDEFINED:
        return {"__remove__": True}
    if isinstance(value, dict):
        cleaned = {}
        for k, v in value.items():
            if _is_event_hook(k):
                continue
            v = _clean(v)
            if isinstance(v, dict) and v and set(v) <= {"inherit"}:
                continue
            cleaned[k] = v
        return cleaned
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def parse_overrides(ts_text: str) -> dict:
    start = ts_text.index("{", ts_text.index("="))
    table = _Parser(ts_text[start:]).parse_object()
    overrides = {}
    for move_id, fields in table.items():
        data = {k: v for k, v in _clean(fields).items() if k != "inherit"}
        if data:
            overrides[move_id] = data
    return overrides


def _read_source(name: str, local_dir: Path | None) -> str:
    if local_dir is not None:
        return (local_dir / LOCAL_NAMES[name]).read_text(encoding="utf-8")
    with urllib.request.urlopen(SHOWDOWN_DATA_URL + SOURCES[name]) as response:
        return response.read().decode("utf-8")


def table_ids(ts_text: str) -> list[str]:
    """Top-level keys of a Showdown data table (one per item / ability)."""
    return sorted(set(re.findall(r"^\t(\w+): \{", ts_text, re.M)))


def main():
    local_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    GAME_DATA.mkdir(exist_ok=True)
    overrides = parse_overrides(_read_source("moves", local_dir))
    OUT_PATH.write_text(json.dumps(overrides, indent=1, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(overrides)} move overrides to {OUT_PATH}")
    ids = {name: table_ids(_read_source(name, local_dir)) for name in ("items", "abilities")}
    IDS_PATH.write_text(json.dumps(ids, indent=1), encoding="utf-8")
    print(f"Wrote {len(ids['items'])} item and {len(ids['abilities'])} ability IDs to {IDS_PATH}")


if __name__ == "__main__":
    main()
