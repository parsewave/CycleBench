#!/usr/bin/env python3
"""Loopback program service. Budget and charges are in retired cluster operations."""
from datetime import datetime, timezone
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import hmac
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SIM = ROOT / "device_vp"
VALIDATE = ROOT / "validate"
EVIDENCE = Path("/var/lib/rtlsim/evidence")
TOKEN = os.environ.get("PROBE_TOKEN", "")
MAX_INPUT = 1048576
MAX_OUTPUT = 65536
CAP = 300000


def limit(name, unit):
    doc = (ROOT / "DEVICE.md").read_text(encoding="utf-8")
    values = re.findall(r"^" + name + r" = ([1-9][0-9]*) " + unit + r"$", doc, re.M)
    if len(values) != 1:
        raise ValueError("invalid or missing " + name)
    return int(values[0])


BUDGET = limit("BUDGET", "operations")
RUN_TIMEOUT = limit("RUN_TIMEOUT", "seconds")
CKPT = re.compile(rb"CKPT c=([012]) idx=(0|[1-9][0-9]?) dt=([1-9][0-9]{0,5}) digest=[0-9a-fA-F]{8}")
DONE = re.compile(rb"DONE c0=([1-9][0-9]{0,5}) c1=([1-9][0-9]{0,5}) c2=([1-9][0-9]{0,5}) mem_crc=[0-9a-fA-F]{8}")


def decode(raw, ops, status):
    """Retain the complete, ordered checkpoint prefix even on a process timeout."""
    totals = [0]*3
    counts = [0]*3
    rows = []
    previous = 0
    done = False
    if len(raw) > MAX_OUTPUT:
        return "output_limit", "", 0
    lines = raw.split(b"\n")
    tail = lines.pop()
    for line in lines:
        checkpoint = CKPT.fullmatch(line)
        if checkpoint and not done:
            core, index, dt = map(int, checkpoint.groups())
            if (core < previous or counts[core] != index or index >= ops//128
                    or totals[core]+dt > CAP):
                status = "invalid_output"
                break
            previous = core
            counts[core] += 1
            totals[core] += dt
            rows.append(line.decode("ascii")+"\n")
            continue
        end = DONE.fullmatch(line)
        if not done and end and counts == [ops//128]*3 and list(map(int, end.groups())) == totals:
            done = True
            if status == "ok":
                rows.append(line.decode("ascii")+"\n")
        else:
            status = "invalid_output"
            break
    if status == "ok" and (tail or not done):
        status = "invalid_output"
    if status != "ok":
        rows = rows[:sum(counts)]
    return status, "".join(rows), sum(counts)


def run_program(program, ops):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.asm"
        path.write_bytes(program)
        try:
            result = subprocess.run([SIM, "--prog", path, "--max-cycles", str(CAP)],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT,
                                    env={"LC_ALL": "C"}, cwd=tmp)
        except subprocess.TimeoutExpired as exc:
            return decode(exc.stdout or b"", ops, "wall_timeout")
        status = "ok" if result.returncode == 0 else "run_failed"
        return decode(result.stdout, ops, status)


class Ledger:
    def __init__(self, path, digest):
        self.digest = digest
        self.db = sqlite3.connect(path)
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS probes(
                probe INTEGER PRIMARY KEY, time TEXT, seconds REAL, sha256 TEXT,
                input_sha256 TEXT, charged INTEGER, remaining INTEGER,
                status TEXT, output TEXT)""")
            self.db.execute("UPDATE probes SET status='interrupted' WHERE status='running'")

    def remaining(self):
        row = self.db.execute("SELECT remaining FROM probes ORDER BY probe DESC LIMIT 1").fetchone()
        return row[0] if row else BUDGET

    def submit(self, body):
        start = time.monotonic()
        stamp = datetime.now(timezone.utc).isoformat()
        remaining = self.remaining()
        status, charged, output = "invalid_input", 0, ""
        try:
            check = subprocess.run([VALIDATE], input=body, capture_output=True, timeout=5,
                                   env={"LC_ALL": "C"})
        except (OSError, subprocess.TimeoutExpired):
            status, check = "service_error", None
        if check is not None and check.returncode == 0:
            ops = int(check.stdout.partition(b"\n")[0].split()[1])
            if 3*ops <= remaining:
                status, charged = "running", 3*ops
            else:
                status = "budget_exceeded"
        # One HTTP request at a time. Persist the reservation before starting the process.
        with self.db:
            pid = self.db.execute("INSERT INTO probes VALUES (NULL,?,?,?,?,?,?,?,?)",
                                  (stamp, 0, self.digest, sha256(body).hexdigest(),
                                   charged, remaining-charged, status, "")).lastrowid
        if status == "running":
            try:
                status, output, intervals = run_program(check.stdout, ops)
                if status in ("run_failed", "wall_timeout"):
                    charged = max(384, intervals*128)
            except OSError:
                status, charged = "service_error", 0
        remaining -= charged
        seconds = round(time.monotonic()-start, 6)
        with self.db:
            self.db.execute("""UPDATE probes SET seconds=?, charged=?, remaining=?,
                               status=?, output=? WHERE probe=?""",
                            (seconds, charged, remaining, status, output, pid))
        return dict(probe=pid, time=stamp, seconds=seconds, charged=charged,
                    remaining=remaining, status=status, output=output, sha256=self.digest)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            # A disconnected client cannot roll back a submitted probe.
            self.close_connection = True

    def log_message(self, *args):
        pass

    def send(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        values = self.headers.get_all("Authorization", [])
        if TOKEN and (len(values) != 1 or not hmac.compare_digest(
                values[0].encode("latin1"), ("Bearer "+TOKEN).encode())):
            self.send(401, {"status": "unauthorized"})
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if self.path not in ("/health", "/budget"):
            return self.send(404, {"status": "unknown_path"})
        ledger = self.server.ledger
        self.send(200, dict(status="ok", budget=BUDGET, remaining=ledger.remaining(),
                            unit="operations", sha256=ledger.digest))

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/run":
            return self.send(404, {"status": "unknown_path"})
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1 or
                not re.fullmatch(r"[1-9][0-9]{0,6}", lengths[0])):
            return self.send(400, {"status": "bad_length"})
        size = int(lengths[0])
        if size > MAX_INPUT:
            return self.send(413, {"status": "too_large"})
        body = self.rfile.read(size)
        if len(body) != size:
            return self.send(400, {"status": "short_body"})
        self.send(200, self.server.ledger.submit(body))


def serve():
    for path in (SIM, VALIDATE):
        if not os.access(path, os.X_OK) or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError("missing executable")
    with SIM.open("rb") as f:
        digest = sha256(f.read()).hexdigest()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with HTTPServer(("127.0.0.1", 8790), Handler) as server:
        server.ledger = Ledger(EVIDENCE / "ledger.sqlite", digest)
        server.serve_forever()


if __name__ == "__main__":
    serve()
