#!/usr/bin/env python3
"""Loopback program service. The datasheet is the source of both service limits."""
import datetime
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
DEVICE = ROOT / "device_vp"
EVIDENCE = Path("/var/lib/rtlsim/evidence")
TOKEN = os.getenv("PROBE_TOKEN", "").encode()
MAX_BYTES = 1048576


def limits(doc):
    def one(pattern):
        found = re.findall(pattern, doc, re.M)
        if len(found) != 1:
            raise ValueError("missing or ambiguous probe limit")
        return int(found[0].replace(",", ""))
    budget = one(r"^Probe budget is ([1-9]\d*(?:,\d{3})*) operations\.$")
    timeout = one(r"^Probe runtime limit is ([1-9]\d*) seconds per program\.$")
    if budget < 256000:
        raise ValueError("insufficient operation budget")
    return budget, timeout


BUDGET, RUN_TIMEOUT = limits((ROOT / "DEVICE.md").read_text())
CKPT = re.compile(rb"CKPT c=([01]) idx=(0|[1-9][0-9]?) delta=([1-9][0-9]{0,5}) crc=([a-fA-F0-9]{8})")


def parse_output(raw):
    if len(raw) > 65536 or not raw.endswith(b"\n"):
        raise ValueError("invalid output size or terminator")
    lines = raw[:-1].split(b"\n")
    status = lines.pop()
    if status not in (b"STATUS OK", b"STATUS TIMEOUT"):
        raise ValueError("missing terminal status")
    counts, elapsed = [0, 0], [0, 0]
    previous = (0, -1)
    for line in lines:
        m = CKPT.fullmatch(line)
        if not m:
            raise ValueError("invalid record")
        c, i, delta = map(int, m.groups()[:3])
        elapsed[c] += delta
        if i != counts[c] or i >= 32 or elapsed[c] > 200000 or (elapsed[c], c) <= previous:
            raise ValueError("invalid interval")
        previous = elapsed[c], c
        counts[c] += 1
    return status.split()[1].decode(), [n * 256 for n in counts]


def charge(status, completed, estimated, diagnostics):
    # A complete interval always counts, even without simulator diagnostics.
    totals = completed.copy()
    for c, base in enumerate(completed):
        m = re.search(rb"\b(?:ret|retired)_?\[?" + str(c).encode() + rb'\]?"?\s*[=:]\s*([0-9]{1,5})\b',
                      diagnostics, re.I)
        n = int(m[1]) if m else -1
        if not (base <= n < base + 256 and n <= 8192) and status == "OK":
            n = estimated[c]
        if base <= n < base + 256 and n <= 8192:
            totals[c] = n
    return max(256, sum(totals))


def execute(data):
    parsed = subprocess.run([ROOT / "reader"], input=data, capture_output=True, timeout=RUN_TIMEOUT)
    if parsed.returncode:
        return 400, "INVALID", 0, None, "invalid assembly"
    counts, program = parsed.stdout.split(b"\n", 1)
    estimate = list(map(int, counts.split()))
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "input.wprog"
        path.write_bytes(program)
        result = subprocess.run([DEVICE, "--program", path], cwd=work, capture_output=True,
                                env={"LC_ALL": "C"}, timeout=RUN_TIMEOUT)
    if result.returncode < 0:
        raise ValueError("abnormal simulator exit")
    if result.returncode and not result.stdout:
        return 400, "REJECTED", 0, None, "simulator rejected program"
    status, complete = parse_output(result.stdout)
    if result.returncode and status != "TIMEOUT":
        raise ValueError("invalid terminal state")
    cost = charge(status, complete, estimate, result.stderr)
    return 200, status, cost, result.stdout.decode("ascii"), None


class Ledger:
    def __init__(self, path, digest):
        path.mkdir(exist_ok=True, parents=True)
        self.path = path / "probes.jsonl"
        self.digest = digest
        self.lock = threading.Lock()
        self.remaining, self.probe = BUDGET, 0
        if self.path.exists():
            with self.path.open("rb") as f:
                for line in f:
                    row = json.loads(line)
                    if (row["sha256"] != digest or row["probe"] != self.probe + 1
                            or row["charged"] < 0 or row["remaining"] != self.remaining - row["charged"]
                            or row["remaining"] < 0):
                        raise ValueError("inconsistent evidence")
                    self.remaining, self.probe = row["remaining"], row["probe"]

    def budget(self):
        return dict(budget=BUDGET, remaining=self.remaining, unit="operations", sha256=self.digest)

    def run(self, data, invalid=False):
        with self.lock:
            start = time.monotonic()
            output, cost = None, 0
            if invalid:
                code, status, error = 400, "INVALID", "invalid request length"
            elif self.remaining < 256:
                code, status, error = 409, "REFUSED", "insufficient operations"
            else:
                try:
                    code, status, cost, output, error = execute(data)
                except subprocess.TimeoutExpired:
                    code, status, error = 504, "WALL_TIMEOUT", "service runtime limit"
                except (ValueError, OSError, subprocess.SubprocessError):
                    code, status, error = 500, "ERROR", "simulation service error"
                if cost > self.remaining:
                    code, status, error = 409, "REFUSED", "insufficient operations"
                    cost, output = 0, None
            receipt = dict(probe=self.probe + 1, charged=cost, remaining=self.remaining - cost,
                           time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                           seconds=round(time.monotonic() - start, 6), unit="operations", status=status,
                           sha256=self.digest, input_sha256=hashlib.sha256(data).hexdigest())
            with self.path.open("ab") as f:
                f.write(json.dumps(receipt, sort_keys=True).encode() + b"\n")
                f.flush()
                os.fsync(f.fileno())
            self.probe, self.remaining = receipt["probe"], receipt["remaining"]
            return code, dict(receipt, output=output, error=error)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            # The ledger is committed before an answer goes on the wire.
            return

    def send_error(self, code, message=None, explain=None):
        self.reply(code, {"error": "invalid HTTP request"})

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        auth = self.headers.get_all("Authorization", [])
        if TOKEN and (len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), b"Bearer " + TOKEN)):
            self.reply(401, {"error": "authorization required"})
            return False
        return True

    def do_GET(self):
        if self.authorized():
            if self.path in ("/budget", "/health"):
                self.reply(200, self.server.ledger.budget())
            else:
                self.reply(404, {"error": "unknown endpoint"})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/run":
            self.reply(404, {"error": "unknown endpoint"})
            return
        fields = self.headers.get_all("Content-Length", [])
        if (len(fields) != 1 or "Transfer-Encoding" in self.headers
                or not re.fullmatch(r"[1-9][0-9]{0,6}", fields[0]) or int(fields[0]) > MAX_BYTES):
            self.reply(*self.server.ledger.run(b"", invalid=True))
            return
        length = int(fields[0])
        data = self.rfile.read(length)
        self.reply(*self.server.ledger.run(data, invalid=len(data) != length))


if __name__ == "__main__":
    if not DEVICE.is_file() or not os.access(DEVICE, os.X_OK) or DEVICE.stat().st_size == 0:
        raise SystemExit("missing simulator")
    with DEVICE.open("rb") as f:
        if f.read(4) != b"\x7fELF":
            raise SystemExit("invalid simulator file")
        f.seek(0)
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    server = ThreadingHTTPServer(("127.0.0.1", 8790), Handler)
    server.ledger = Ledger(EVIDENCE, digest)
    (EVIDENCE / "device_vp.sha256").write_text(digest + "\n")
    server.serve_forever()
