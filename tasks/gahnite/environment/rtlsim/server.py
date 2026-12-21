#!/usr/bin/env python3
"""Loopback program service with a persistent operation budget."""
from datetime import datetime, timezone
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import time

from probe import MAX_BYTES, check, validate

BASE = Path(__file__).resolve().parent
DEVICE = BASE / "device_vp"
EVIDENCE = Path("/var/lib/rtlsim/evidence")
TOKEN = os.environ.get("PROBE_TOKEN", "")
SPEC = (BASE / "DEVICE.md").read_text()


def setting(key):
    values = re.findall(r"^" + key + r" = ([1-9][0-9]*)$", SPEC, re.M)
    check(len(values) == 1, "missing or duplicate " + key)
    return int(values[0])


BUDGET = setting("PROBE_BUDGET")
RUN_TIMEOUT = setting("RUN_TIMEOUT")
MINIMUM = setting("MIN_CHARGE")
LIMIT = setting("CYCLE_LIMIT")
CKPT = re.compile(rb"CKPT s([01]) idx=([0-9]{1,4}) ops=128 cyc=([0-9]{1,6}) digest=([0-9a-fA-F]{8})")
DONE = re.compile(rb"DONE status=(OK|LIMIT|ERR) ops0=([0-9]{1,6}) ops1=([0-9]{1,6}) ckpts=([0-9]{1,4}) digest0=([0-9a-fA-F]{8}) digest1=([0-9a-fA-F]{8})")


def parse_output(raw, timeout=False, rc=0):
    """Keep complete checkpoint records on interruption. Never invent a terminal line."""
    counts, elapsed, hashes = [0, 0], [0, 0], [0x811c9dc5]*2
    previous = (0, -1)
    records = []
    lines = raw.split(b"\n")
    for line in lines:
        match = CKPT.fullmatch(line)
        if not match:
            break
        s, idx, delta = map(int, match.groups()[:3])
        stamp = elapsed[s] + delta
        if not (idx == counts[s] and 128 <= delta and stamp <= LIMIT and
                previous < (stamp, s) and len(records) < 1024):
            break
        previous = stamp, s
        counts[s] += 1
        elapsed[s] = stamp
        hashes[s] = int(match[4], 16)
        records.append(line)
    count = len(records)
    done = DONE.fullmatch(lines[count]) if count < len(lines) else None
    if done and lines[count+1:] in ([], [b""]):
        state = done[1].decode()
        ops = [int(done[2]), int(done[3])]
        intervals = sum(n//128 for n in ops)
        consistent = (int(done[4]) == count == min(1024, intervals) and
                      (intervals <= 1024 or (state == "ERR" and intervals <= 1026)) and
                      all(0 <= n - 128*counts[s] <= min(128, LIMIT - elapsed[s]) and
                          (n != 128*counts[s] or int(done[5+s], 16) == hashes[s])
                          for s, n in enumerate(ops)))
        if consistent and (state != "OK" or rc == 0):
            return state, max(MINIMUM, sum(ops)), raw.decode("ascii").rstrip("\n") + "\n"
    partial = b"".join(row + b"\n" for row in records)
    return "TIMEOUT" if timeout else "FAILED", max(MINIMUM, 128*count), partial.decode("ascii")


def simulate(data):
    with tempfile.TemporaryDirectory() as work:
        program = Path(work) / "program.txt"
        program.write_bytes(data)
        try:
            run = subprocess.run([DEVICE, "--program", program], cwd=work,
                                 env={"LC_ALL": "C", "SC_COPYRIGHT_MESSAGE": "DISABLE"},
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=RUN_TIMEOUT, check=False)
        except subprocess.TimeoutExpired as exc:
            return parse_output(exc.stdout or b"", timeout=True)
        return parse_output(run.stdout, rc=run.returncode)


class Ledger:
    def __init__(self, path, binary):
        self.binary = binary
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS probes(
            probe INTEGER PRIMARY KEY, charged INTEGER, remaining INTEGER, time TEXT,
            seconds REAL, binary_sha256 TEXT, program_sha256 TEXT, status TEXT,
            program BLOB, output TEXT)""")
        row = self.db.execute("SELECT binary_sha256 FROM probes LIMIT 1").fetchone()
        check(not row or row[0] == binary, "simulator identity changed")

    def budget(self):
        row = self.db.execute("SELECT probe, remaining FROM probes ORDER BY probe DESC LIMIT 1").fetchone()
        n, left = row or (0, BUDGET)
        return dict(probes=n, remaining=left, budget=BUDGET, binary_sha256=self.binary)

    def run(self, data):
        before = self.budget()
        left = before["remaining"]
        if left < MINIMUM:
            return 409, {"error": "insufficient budget"}
        start = time.monotonic()
        stamp = datetime.now(timezone.utc).isoformat()
        state, cost, result = simulate(data)
        if cost > left:
            state, cost, result = "OVER_BUDGET", 0, ""
        receipt = dict(probe=before["probes"]+1, charged=cost, remaining=left-cost,
                       time=stamp, seconds=time.monotonic()-start, binary_sha256=self.binary,
                       program_sha256=hashlib.sha256(data).hexdigest(), status=state)
        with self.db:
            self.db.execute("""INSERT INTO probes VALUES
                (:probe,:charged,:remaining,:time,:seconds,:binary_sha256,:program_sha256,
                 :status,:program,:output)""", dict(receipt, program=data, output=result))
        if state == "OVER_BUDGET":
            return 409, {"error": "program exceeds remaining budget"}
        return 200, dict(receipt, output=result)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def answer(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authenticated(self):
        if not TOKEN:
            return True
        auth = self.headers.get_all("Authorization", [])
        return len(auth) == 1 and hmac.compare_digest(auth[0].encode(), ("Bearer " + TOKEN).encode())

    def do_GET(self):
        if not self.authenticated():
            return self.answer(401, {"error": "unauthorized"})
        if self.path in ("/budget", "/health"):
            return self.answer(200, self.server.ledger.budget())
        self.answer(404, {"error": "unknown route"})

    def do_POST(self):
        if not self.authenticated():
            return self.answer(401, {"error": "unauthorized"})
        if self.path != "/run":
            return self.answer(404, {"error": "unknown route"})
        sizes = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(sizes) != 1 or
                not re.fullmatch(r"[1-9][0-9]{0,6}", sizes[0])):
            return self.answer(400, {"error": "invalid length"})
        size = int(sizes[0])
        if size > MAX_BYTES:
            return self.answer(413, {"error": "program too large"})
        try:
            data = self.rfile.read(size)
            check(len(data) == size, "short body")
            validate(data)
        except (ValueError, TimeoutError) as exc:
            return self.answer(400, {"error": str(exc)})
        self.answer(*self.server.ledger.run(data))


def main():
    check(DEVICE.is_file() and DEVICE.stat().st_size and os.access(DEVICE, os.X_OK),
          "missing executable")
    identity = hashlib.sha256(DEVICE.read_bytes()).hexdigest()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    # A single dispatcher serializes admission, simulation and ledger commit.
    with HTTPServer(("127.0.0.1", 8790), Handler) as server:
        server.ledger = Ledger(EVIDENCE / "ledger.sqlite", identity)
        server.serve_forever()


if __name__ == "__main__":
    main()
