"""
Pool of Pokemon Showdown simulator workers (src/node/sim_worker.js), used by the search.

Each worker is a Node process holding battles it built; requests are JSON lines. Calls are blocking
and thread-safe per worker, so the search runs one Python thread per worker to keep them all busy.
"""

import json
import subprocess
import threading
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "node" / "sim_worker.js"


class SimulatorError(RuntimeError):
    pass


class SimWorker:
    def __init__(self, node: str = "node"):
        self.process = subprocess.Popen(
            [node, str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.lock = threading.Lock()
        self.next_id = 0
        self.call("ping")

    def call(self, cmd: str, **payload) -> dict:
        with self.lock:
            self.next_id += 1
            request = {"id": self.next_id, "cmd": cmd, **payload}
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise SimulatorError("simulator worker exited")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise SimulatorError(reply.get("error", "unknown simulator error"))
        return reply

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.terminate()


class SimPool:
    """A fixed set of workers; `worker(i)` picks one round-robin by index."""

    def __init__(self, size: int, node: str = "node"):
        self.workers = [SimWorker(node) for _ in range(size)]

    def __len__(self) -> int:
        return len(self.workers)

    def worker(self, index: int) -> SimWorker:
        return self.workers[index % len(self.workers)]

    def close(self):
        for worker in self.workers:
            worker.close()
