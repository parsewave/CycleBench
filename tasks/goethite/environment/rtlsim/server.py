#!/usr/bin/env python3
"""Loopback program service. A single request owns admission through settlement."""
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

ROOT = Path(__file__).resolve().parent
DEVICE = ROOT / "device_vp"
EVIDENCE = Path("/var/lib/rtlsim/evidence")
DOC = ROOT / "DEVICE.md"
if not DOC.exists():
    DOC = ROOT.parent / "kit" / "DEVICE.md"


def limit(label, unit):
    matches = re.findall(r"^" + re.escape(label) + r" ([1-9][0-9]*) " +
                         re.escape(unit) + r"\.$", DOC.read_text(), re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one {label} in DEVICE.md")
    return int(matches[0])


BUDGET = limit("Probe budget", "operations")
RUN_TIMEOUT = limit("Probe timeout", "seconds")
MAX_CYCLES = limit("Simulation cap", "cycles")
MAX_INPUT = 4194304
MAX_OUTPUT = 65536
TOKEN = os.environ.get("PROBE_TOKEN", "").encode()
CHILD_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
CKPT = re.compile(rb"CKPT ([012]) ([0-9]{1,3}) ([0-9]{1,7}) ([0-9a-fA-F]{8})")
DONE = re.compile(rb"DONE ([0-9]{1,7})" + rb" ([0-9]{1,4})"*3 + rb" ([0-9a-fA-F]{8})"*3)


def parse_output(raw, work, interrupted=False):
    """Only complete interval records survive an interrupted run."""
    if len(raw) > MAX_OUTPUT:
        raise ValueError("output size")
    if interrupted:
        raw = raw[:raw.rfind(b"\n")+1]
    if raw and not raw.endswith(b"\n"):
        raise ValueError("unterminated output")
    counts, elapsed, crc = [0]*3, [0]*3, [0]*3
    prev = (0, -1)
    done = False
    for line in raw.split(b"\n")[:-1]:
        if done:
            raise ValueError("trailing data")
        rec = CKPT.fullmatch(line)
        if rec:
            e, idx, delta = map(int, rec.groups()[:3])
            counts[e] += 1
            elapsed[e] += delta
            crc[e] = int(rec[4], 16)
            if (idx != counts[e] or idx*128 > work[e] or delta == 0 or
                    elapsed[e] > MAX_CYCLES or (elapsed[e], e) <= prev):
                raise ValueError("invalid interval")
            prev = elapsed[e], e
            continue
        end = DONE.fullmatch(line)
        if not end or interrupted:
            raise ValueError("invalid terminal record")
        total = int(end[1])
        if not max(1, max(elapsed)) <= total <= MAX_CYCLES:
            raise ValueError("invalid total")
        for e, ops in enumerate(work):
            if (int(end[e+2]) != ops or counts[e] != ops//128 or
                    (ops % 128 == 0 and int(end[e+5], 16) != crc[e])):
                raise ValueError("inconsistent result")
        done = True
    if not done and not interrupted:
        raise ValueError("no DONE")
    return raw.decode("ascii")


def simulate(program, work):
    with tempfile.NamedTemporaryFile() as f:
        f.write(program)
        f.flush()
        try:
            run = subprocess.run([DEVICE, "--prog", f.name, "--max-cycles", str(MAX_CYCLES)],
                                 stdin=subprocess.DEVNULL, capture_output=True,
                                 env=CHILD_ENV, timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired as ex:
            return "wall_timeout", parse_output(ex.stdout or b"", work, True)
    if run.returncode or (run.stdout.startswith(b"CKPT ") and b"\nDONE " not in run.stdout):
        partial = parse_output(run.stdout, work, True)
        if partial or run.returncode == 2 or b"timeout" in run.stderr.lower():
            return "timeout", partial
        return "simulation_error", ""
    return "done", parse_output(run.stdout, work)


class Ledger:
    def __init__(self, path, digest):
        self.digest = digest
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS probes (
                probe INTEGER PRIMARY KEY, charged INTEGER NOT NULL, remaining INTEGER NOT NULL,
                time REAL, seconds REAL, sha256 TEXT, input_sha256 TEXT, status TEXT, output TEXT)""")
            self.db.execute("UPDATE probes SET status='interrupted' WHERE status='running'")

    def budget(self):
        row = self.db.execute("SELECT remaining FROM probes ORDER BY probe DESC LIMIT 1").fetchone()
        return dict(budget=BUDGET, remaining=row[0] if row else BUDGET, unit="operations")

    def record(self, data, start, charge, status):
        left = self.budget()["remaining"] - charge
        with self.db:
            cur = self.db.execute("INSERT INTO probes VALUES(NULL,?,?,?,?,?,?,?,?)",
                                  (charge, left, start, max(0, time.time()-start), self.digest,
                                   hashlib.sha256(data).hexdigest(), status, ""))
        return cur.lastrowid

    def receipt(self, pid):
        row = self.db.execute("SELECT * FROM probes WHERE probe=?", (pid,)).fetchone()
        return dict(row, unit="operations")

    def reject(self, data, start, message):
        pid = self.record(data, start, 0, "rejected")
        return 400, dict(self.receipt(pid), error=message)

    def run(self, data, start):
        try:
            check = subprocess.run([ROOT / "validate"], input=data, capture_output=True,
                                   env=CHILD_ENV, timeout=RUN_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            return self.reject(data, start, "admission unavailable")
        if check.returncode:
            return self.reject(data, start, check.stderr[:200].decode("ascii", "replace").strip()
                               or "invalid program")
        header, program = check.stdout.split(b"\n", 1)
        work = tuple(map(int, header.split()))
        charge = max(128, sum(work))
        if charge > self.budget()["remaining"]:
            return self.reject(data, start, "insufficient operations")
        pid = self.record(data, start, charge, "running")
        try:
            status, out = simulate(program, work)
        except (OSError, ValueError):
            status, out = "simulation_error", ""
        with self.db:
            self.db.execute("UPDATE probes SET seconds=?,status=?,output=? WHERE probe=?",
                            (max(0, time.time()-start), status, out, pid))
        return 200, self.receipt(pid)


class Request(BaseHTTPRequestHandler):
    timeout = 10

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            # A closed connection cannot roll back a recorded admission.
            pass

    def log_message(self, *_):
        pass

    def reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authenticated(self):
        auth = self.headers.get_all("Authorization", [])
        if TOKEN and (len(auth) != 1 or not hmac.compare_digest(auth[0].encode("latin1"), b"Bearer "+TOKEN)):
            self.reply(401, {"error": "unauthorized"})
            return False
        return True

    def do_GET(self):
        if not self.authenticated():
            return
        if self.path == "/health":
            self.reply(200, {"status": "ok"})
        elif self.path == "/budget":
            self.reply(200, self.server.ledger.budget())
        else:
            self.reply(404, {"error": "unknown endpoint"})

    def do_POST(self):
        if not self.authenticated():
            return
        if self.path != "/run":
            self.reply(404, {"error": "unknown endpoint"})
            return
        ledger, start = self.server.ledger, time.time()
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1 or
                not re.fullmatch(r"[0-9]{1,10}", lengths[0]) or not 0 < int(lengths[0]) <= MAX_INPUT):
            self.reply(*ledger.reject(b"", start, "invalid body length"))
            return
        n = int(lengths[0])
        try:
            raw = self.rfile.read(n)
        except (TimeoutError, ConnectionResetError):
            raw = b""
        if len(raw) != n:
            self.reply(*ledger.reject(raw, start, "incomplete body"))
            return
        self.reply(*ledger.run(raw, start))


def main():
    if not os.access(DEVICE, os.X_OK) or not os.access(ROOT / "validate", os.X_OK):
        raise SystemExit("missing executable")
    with DEVICE.open("rb") as f:
        if f.read(4) != b"\x7fELF":
            raise SystemExit("invalid executable")
        f.seek(0)
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    with HTTPServer(("127.0.0.1", 8790), Request) as server:
        server.ledger = Ledger(EVIDENCE / "ledger.sqlite", digest)
        server.serve_forever()


if __name__ == "__main__":
    main()
