"""
Reasoning server: serves the bot's decision logs (decisions.jsonl, written by play.py and arena.py)
to the reasoning panel (src/userscript/destiny-knot-reasoning.user.js), which shows them inside
Pokemon Showdown: live during a battle, and turn by turn afterwards in the battle room, on
replay.pokemonshowdown.com, and on the bot's saved local replays.

Usage (from src/python):

    python reasoning_server.py                    # reads every decisions.jsonl under logs/
    python reasoning_server.py --logs ../../logs/arena/20261214-160000

Then open http://127.0.0.1:8765 for the list of logged battles (each with its saved replay and the
panel), or install the userscript to get the panel on Showdown itself.

It listens on 127.0.0.1 only, so nothing outside this computer can reach it, and only Showdown's
own pages (and its own) may read it from a browser.

Endpoints:
    /api/battles                    every logged battle, newest first
    /api/battle?server=&tag=        one battle's records, grouped by the bot account that wrote them
    /api/live?server=&tag=          the decision each bot is searching right now (live-<tag>.json, rewritten
                                    by the bot about every 2 s while it thinks), by bot account
    /replay?server=&tag=            the saved replay with the panel
    /panel.js                       the panel script (the userscript file)
"""

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[2]
PANEL = REPO / "src" / "userscript" / "destiny-knot-reasoning.user.js"
HOST = "127.0.0.1"
LIVE_MAX_AGE = 90  # seconds: an older live file was left by a bot that stopped mid-search
ALLOWED_ORIGINS = re.compile(r"^https://(play\.pokemonshowdown\.com|replay\.pokemonshowdown\.com|[a-z0-9-]+\.psim\.us)$")


def battle_key(server: str, tag: str) -> tuple[str, str]:
    """(server, battle tag). Replay ids lack the "battle-" prefix and private ones end in "-<password>pw"."""
    tag = re.sub(r"-[a-z0-9]+pw$", "", tag.strip().lower())
    return server or "local", tag if tag.startswith("battle-") else f"battle-{tag}"


def replay_file(entry: dict, tag: str) -> Path | None:
    """The battle's saved replay: the path its result record gives, else <log folder>/replays/*<tag>.html."""
    for p in entry["replays"].values():
        if Path(p).is_file():
            return Path(p)
    for folder in entry["folders"]:
        found = sorted((folder / "replays").glob(f"*{tag}.html"))
        if found:
            return found[0]
    return None


class LogIndex:
    """All records of every decisions.jsonl under the log folders, read incrementally."""

    def __init__(self, roots: list[Path]):
        self.roots = roots
        self.offsets: dict[Path, int] = {}
        self.battles: dict[tuple[str, str], dict] = {}
        self.lock = threading.Lock()

    def refresh(self):
        with self.lock:
            for root in self.roots:
                files = [root] if root.is_file() else root.rglob("decisions.jsonl")
                for path in files:
                    self._read(path)

    def _read(self, path: Path):
        size = path.stat().st_size
        start = self.offsets.get(path, 0)
        if size < start:  # rewritten: read again
            start = 0
        if size == start:
            return
        with path.open("rb") as f:
            f.seek(start)
            data = f.read()
        end = data.rfind(b"\n") + 1  # leave a half-written last line for next time
        self.offsets[path] = start + end
        for line in data[:end].decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if "battle" not in record:
                continue
            key = battle_key(record.get("server", "local"), record["battle"])
            entry = self.battles.setdefault(key, {"bots": {}, "updated": "", "replays": {}, "folders": set()})
            entry["folders"].add(path.parent)
            bot = record.get("player") or path.parent.name
            entry["bots"].setdefault(bot, []).append(record)
            entry["updated"] = max(entry["updated"], record.get("time", ""))
            if record.get("kind") == "result" and record.get("replay"):
                entry["replays"][bot] = record["replay"]

    def live(self, server: str, tag: str) -> dict:
        """The live search snapshots for a battle (see play.py), by bot account."""
        key = battle_key(server, tag)
        with self.lock:
            entry = self.battles.get(key)
            folders = list(entry["folders"]) if entry else []
        found = {}
        for folder in folders:
            path = folder / f"live-{key[1]}.json"
            try:
                if time.time() - path.stat().st_mtime > LIVE_MAX_AGE:
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):  # none, or being replaced right now
                continue
            found[data.get("player") or folder.name] = data
        return found

    def summary(self) -> list[dict]:
        rows = []
        for (server, tag), entry in self.battles.items():
            bots = []
            for name, records in entry["bots"].items():
                result = next((r for r in records if r.get("kind") == "result"), None)
                first = records[0]
                bots.append({"player": name, "role": first.get("role"), "opponent": first.get("opponent"),
                             "result": result and result.get("result"), "decisions": len(records)})  # fmt: skip
            rows.append({"server": server, "battle": tag, "updated": entry["updated"], "bots": bots,
                         "replay": replay_file(entry, tag) is not None})  # fmt: skip
        return sorted(rows, key=lambda r: r["updated"], reverse=True)


INDEX_PAGE = """<!DOCTYPE html>
<meta charset="utf-8"><title>Destiny Knot reasoning</title>
<style>
 body{font:14px/1.45 Verdana,sans-serif;margin:24px;color:#191919;background:#f9f9f9}
 table{border-collapse:collapse;background:#fff}td,th{padding:6px 10px;border-bottom:1px solid #e4e4e4;text-align:left}
 th{color:#666;font-weight:normal}a{color:#1b64be}
</style>
<h1>Destiny Knot reasoning</h1>
<p>Logged battles, newest first. A replay opens with the reasoning panel (toggle it with the
<b>DK</b> button). Install the userscript to get the same panel on Pok&eacute;mon Showdown.</p>
<table id="t"><tr><th>Time</th><th>Server</th><th>Battle</th><th>Bots (side, opponent, result)</th><th></th></tr></table>
<script>
fetch('/api/battles').then(r => r.json()).then(rows => {
  const t = document.getElementById('t');
  for (const r of rows) {
    const tr = t.insertRow();
    const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
    const bots = r.bots.map(b => `${esc(b.player)} (${esc(b.role)}, vs ${esc(b.opponent)}, ${esc(b.result || 'in progress')})`).join('<br>');
    const q = `server=${encodeURIComponent(r.server)}&tag=${encodeURIComponent(r.battle)}`;
    tr.innerHTML = `<td>${esc(r.updated)}</td><td>${esc(r.server)}</td><td>${esc(r.battle)}</td><td>${bots}</td>` +
      `<td>${r.replay ? `<a href="/replay?${q}">replay + reasoning</a>` : ''}</td>`;
  }
});
</script>
"""


def make_handler(index: LogIndex):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _cors(self):
            origin = self.headers.get("Origin", "")
            if ALLOWED_ORIGINS.match(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Vary", "Origin")

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200):
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET")
            self.end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self._send(200, INDEX_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif url.path == "/panel.js":
                    self._send(200, PANEL.read_bytes(), "text/javascript; charset=utf-8")
                elif url.path == "/api/battles":
                    index.refresh()
                    self._json(index.summary())
                elif url.path == "/api/battle":
                    index.refresh()
                    entry = index.battles.get(battle_key(query.get("server", "local"), query.get("tag", "")))
                    self._json({"bots": entry["bots"]} if entry else {"bots": {}})
                elif url.path == "/api/live":
                    self._json({"live": index.live(query.get("server", "local"), query.get("tag", ""))})
                elif url.path == "/replay":
                    index.refresh()
                    self._replay(query)
                else:
                    self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _replay(self, query: dict):
            key = battle_key(query.get("server", "local"), query.get("tag", ""))
            entry = index.battles.get(key)
            path = replay_file(entry, key[1]) if entry else None
            if path is None:
                self._send(404, b"no saved replay for this battle", "text/plain")
                return
            html = path.read_text(encoding="utf-8")
            context = json.dumps({"server": key[0], "tag": key[1]})
            inject = (f"<script>window.DK_CONTEXT = {context};</script>"
                      "<script src=\"/panel.js\" defer></script>")  # fmt: skip
            html = html.replace("</head>", inject + "</head>", 1) if "</head>" in html else inject + html
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Serve the bot's decision logs to the reasoning panel")
    parser.add_argument("--logs", type=Path, nargs="+", default=[REPO / "logs"],
                        help="log folders or decisions.jsonl files (default: everything under logs/)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    index = LogIndex([p.resolve() for p in args.logs])
    index.refresh()
    server = ThreadingHTTPServer((HOST, args.port), make_handler(index))
    print(f"Reasoning server on http://{HOST}:{args.port} ({len(index.battles)} logged battles)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
