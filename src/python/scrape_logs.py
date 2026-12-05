"""
Downloads public Pokemon Showdown replays for the Destiny Knot formats.

Usage (from src/python):

    python scrape_logs.py                                  # all formats in FORMATS
    python scrape_logs.py --formats gen9championsvgc2026regmcbo3
    python scrape_logs.py --full                           # re-walk each format's whole history
    python scrape_logs.py --concurrency 8                  # gentler on Showdown's servers

Replays are appended to data/replays/<format>.jsonl, one replay JSON object per line
(as served by https://replay.pokemonshowdown.com/<id>.json). A run can be stopped at any
time; every downloaded replay is already on disk.

How no replay is missed
- Showdown's replay search returns replays newest first, 51 per page, older pages via
  `before=<uploadtime>`. Each page continues from the oldest upload time on the previous page
  (inclusive), so replays uploaded in the same second as a page boundary are not skipped.
- data/replays/scrape_state.json stores, per format, `complete_until`: an upload time up to
  which every search result has been found and either downloaded or recorded in `failed`.
  A normal run walks back to that point (minus an overlap), downloads every replay that is not
  on disk yet, and retries everything in `failed`. Replays that still fail stay in `failed`.
- `--full` ignores `complete_until` and walks each format's whole history.
"""

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import httpx

FORMATS = [
    "gen9championsvgc2026regmabo3",
    "gen9championsvgc2026regmbbo3",
    "gen9championsvgc2026regmcbo3",
]
REPLAY_SITE = "https://replay.pokemonshowdown.com"
REPLAYS_DIR = Path(__file__).resolve().parents[2] / "data" / "replays"
STATE_PATH = REPLAYS_DIR / "scrape_state.json"

PAGE_SIZE = 51  # Showdown returns 51 results when there is at least one more page
OVERLAP_SECONDS = 24 * 60 * 60  # re-check a day before the checkpoint
MAX_ATTEMPTS = 6
REQUEST_TIMEOUT = 30.0
DEFAULT_CONCURRENCY = 16
DOWNLOAD_BATCH = 2000  # replays queued at once; the file is flushed after each batch
_ID_AT_LINE_START = re.compile(r'^\{"id": "([^"]+)"')


def replay_file(format_id: str) -> Path:
    return REPLAYS_DIR / f"{format_id}.jsonl"


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict):
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    tmp.replace(STATE_PATH)


def saved_replay_ids(format_id: str) -> set[str]:
    """IDs already on disk for a format (reads only the start of each line when possible)."""
    path = replay_file(format_id)
    ids = set()
    if not path.exists():
        return ids
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            match = _ID_AT_LINE_START.match(line)
            if match:
                ids.add(match.group(1))
            elif line.strip():
                ids.add(json.loads(line)["id"])
    return ids


GONE = object()  # the server says this replay doesn't exist (deleted or made private)


async def _get_json(client: httpx.AsyncClient, url: str, params: dict | None = None):
    """GET with retries: backs off on rate limiting (429), server errors and network errors.
    Returns GONE for a 404, or None after MAX_ATTEMPTS failures."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = await client.get(url, params=params)
            if response.status_code == 200:
                return response.json()
            if response.status_code == 404:
                return GONE
            retry_after = response.headers.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
        except (httpx.HTTPError, json.JSONDecodeError):
            delay = 2**attempt
        await asyncio.sleep(min(delay, 60))
    return None


async def find_replays(client: httpx.AsyncClient, format_id: str, stop_before: int | None) -> tuple[dict, bool]:
    """Walks the search results newest-first until upload times drop below `stop_before`
    (or the history ends). Returns ({replay id: uploadtime}, walk_completed)."""
    found: dict[str, int] = {}
    before = int(time.time()) + 1
    pages = 0
    while True:
        page = await _get_json(client, f"{REPLAY_SITE}/search.json", {"format": format_id, "before": before})
        if page is None or page is GONE:
            print(f"  search failed at before={before}; stopping this walk early")
            return found, False
        pages += 1
        new = {entry["id"]: entry["uploadtime"] for entry in page if entry["id"] not in found}
        found.update(new)
        if pages % 50 == 0:
            oldest = time.strftime("%Y-%m-%d", time.gmtime(page[-1]["uploadtime"]))
            print(f"  {pages} search pages, {len(found)} replays found, back to {oldest}")
        if len(page) < PAGE_SIZE:
            return found, True  # reached the oldest replay
        oldest_time = page[-1]["uploadtime"]
        if stop_before is not None and oldest_time < stop_before:
            return found, True
        # Continue from the oldest upload time on this page, inclusive, so same-second replays
        # aren't skipped; if a page brought nothing new, step strictly older to keep moving.
        before = oldest_time + 1 if new else oldest_time


async def download_replays(
    client: httpx.AsyncClient, format_id: str, replay_ids: list[str], concurrency: int
) -> list[str]:
    """Downloads replays and appends each to the format's file as soon as it arrives.
    Returns the IDs that could not be downloaded (replays that no longer exist are dropped)."""
    semaphore = asyncio.Semaphore(concurrency)
    failed: list[str] = []
    gone = 0
    done = 0

    async def fetch(replay_id: str):
        async with semaphore:
            return replay_id, await _get_json(client, f"{REPLAY_SITE}/{replay_id}.json")

    with open(replay_file(format_id), "a", encoding="utf-8") as out:
        for start in range(0, len(replay_ids), DOWNLOAD_BATCH):
            batch = replay_ids[start : start + DOWNLOAD_BATCH]
            for next_result in asyncio.as_completed([fetch(r) for r in batch]):
                replay_id, replay = await next_result
                if replay is GONE:
                    gone += 1
                elif replay is None or "log" not in replay:
                    failed.append(replay_id)
                else:
                    # Keep "id" as the first key so saved_replay_ids can read it cheaply
                    out.write(json.dumps({"id": replay["id"], **replay}) + "\n")
                done += 1
            out.flush()
            print(f"  downloaded {done - len(failed) - gone}/{len(replay_ids)} ({len(failed)} failed, {gone} no longer exist)")
    return failed


async def scrape_format(client: httpx.AsyncClient, format_id: str, state: dict, full: bool, concurrency: int):
    format_state = state.setdefault(format_id, {"complete_until": None, "failed": []})
    checkpoint = None if full else format_state["complete_until"]
    print(f"{format_id}: walking search " + ("(full history)" if checkpoint is None else "since last checkpoint"))
    started = int(time.time())
    found, walk_completed = await find_replays(
        client, format_id, None if checkpoint is None else checkpoint - OVERLAP_SECONDS
    )
    saved = saved_replay_ids(format_id)
    to_download = sorted((set(found) | set(format_state["failed"])) - saved)
    print(f"  {len(found)} replays in search, {len(saved)} already saved, {len(to_download)} to download")

    failed = await download_replays(client, format_id, to_download, concurrency) if to_download else []
    format_state["failed"] = sorted(failed)
    if walk_completed:
        # Everything uploaded before this run started has now been seen (failures are kept in
        # "failed"), so the next run only needs to look back to here
        format_state["complete_until"] = started
    save_state(state)
    print(f"  done: {len(failed)} downloads to retry next run")


async def main(formats: list[str], full: bool, concurrency: int, replays_dir: Path = REPLAYS_DIR):
    global REPLAYS_DIR, STATE_PATH
    REPLAYS_DIR, STATE_PATH = replays_dir, replays_dir / STATE_PATH.name
    REPLAYS_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(http2=True, timeout=REQUEST_TIMEOUT, limits=limits) as client:
        for format_id in formats:
            await scrape_format(client, format_id, state, full, concurrency)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Pokemon Showdown replays into data/replays/")
    parser.add_argument("--formats", nargs="+", default=FORMATS, help="Showdown format IDs (default: all)")
    parser.add_argument("--full", action="store_true", help="walk each format's whole search history")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="parallel downloads")
    parser.add_argument("--dir", type=Path, default=REPLAYS_DIR, help="replay folder (default: data/replays)")
    args = parser.parse_args()
    asyncio.run(main(args.formats, args.full, args.concurrency, args.dir))
