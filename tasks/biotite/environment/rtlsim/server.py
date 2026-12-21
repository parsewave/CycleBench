#!/usr/bin/env python3
import hashlib
import hmac
import json
import os
import re
import signal
import sys
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SPEC = Path(os.environ.get("DEVICE_SPEC", "/opt/rtlsim/DEVICE.md"))
DEVICE = Path(os.environ.get("DEVICE_BIN", "/opt/rtlsim/device/device_vp"))
EVIDENCE = Path(os.environ.get("EVIDENCE_DIR", "/var/lib/rtlsim/evidence"))
HOST = "127.0.0.1"
PORT = 8790
TOKEN = os.environ.get("PROBE_TOKEN", "")
LOCK = threading.Lock()


def limit(name):
    text = SPEC.read_text(encoding="utf-8")
    match = re.search(r"`" + re.escape(name) + r"`\s*\|\s*([0-9]+)", text)
    if not match:
        raise RuntimeError("missing limit " + name)
    return int(match.group(1))


BUDGET = limit("budget_ops")
MINIMUM_CHARGE = limit("minimum_charge")
MAX_TOTAL_OPS = limit("max_total_ops")
RUN_TIMEOUT = limit("run_timeout_seconds")
MAX_BYTES = limit("max_bytes")
CYCLE_LIMIT = limit("default_cycle_limit")
STATE = EVIDENCE / "budget.json"
_remaining = BUDGET
_probe_no = 0


def load_state():
    global _remaining, _probe_no
    try:
        obj = json.loads(STATE.read_text(encoding="utf-8"))
        if obj.get("budget") == BUDGET:
            _remaining = max(0, min(BUDGET, int(obj.get("remaining", BUDGET))))
            _probe_no = max(0, int(obj.get("probe_no", 0)))
    except (OSError, ValueError, TypeError):
        pass


def save_state():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_name("." + STATE.name + ".tmp")
    tmp.write_text(json.dumps({"budget": BUDGET, "remaining": _remaining, "probe_no": _probe_no}, sort_keys=True), encoding="utf-8")
    os.replace(tmp, STATE)


def device_sha256():
    if not DEVICE.is_file():
        return ""
    digest = hashlib.sha256()
    with DEVICE.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def integer(text, signed=False):
    if not re.fullmatch(r"[+-]?(?:0[xX][0-9a-fA-F]+|[0-9]+)", text):
        raise ValueError("invalid integer")
    sign = -1 if text.startswith("-") else 1
    body = text[1:] if text[:1] in "+-" else text
    value = sign * int(body[2:], 16) if body.lower().startswith("0x") else sign * int(body, 10)
    if not signed and value < 0:
        raise ValueError("negative integer")
    return value


def validate(program):
    try:
        program.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("program must be ASCII") from exc
    selected = None
    rows = [0, 0]
    entries = [0, 0]
    empty_rows = [0, 0]
    saw_row = False
    current_mode = None
    current_nz = 0
    for raw in program.split("\n"):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        op = fields[0]
        if op == "VEC":
            if len(fields) != 3:
                raise ValueError("VEC fields")
            address, value = integer(fields[1]), integer(fields[2], signed=True)
            if address >= 0x20000 or not (-0x80000000 <= value < 0x100000000):
                raise ValueError("VEC range")
        elif op == "VEC_SEQ":
            if len(fields) != 5:
                raise ValueError("VEC_SEQ fields")
            address = integer(fields[1])
            count = integer(fields[2])
            seed = integer(fields[3], signed=True)
            step = integer(fields[4], signed=True)
            if (address >= 0x20000 or count <= 0 or address + count > 0x20000 or
                    not (-0x80000000 <= seed < 0x100000000) or not (-0x80000000 <= step < 0x100000000)):
                raise ValueError("VEC_SEQ range")
        elif op == "STREAM":
            if len(fields) != 2 or fields[1] not in ("0", "1"):
                raise ValueError("STREAM fields")
            if saw_row and current_mode == "UPD" and current_nz == 0:
                raise ValueError("empty UPD row")
            if saw_row and current_mode in ("SPMV", "CONST_MAC") and current_nz == 0:
                empty_rows[selected] += 1
            selected = int(fields[1])
            saw_row = False
            current_mode = None
            current_nz = 0
        elif op == "ROW":
            if selected is None or len(fields) != 3 or fields[1] not in ("SPMV", "UPD", "CONST_MAC"):
                raise ValueError("ROW fields")
            mode = fields[1]
            destination = integer(fields[2])
            if destination >= 0x20000 or (mode == "UPD" and destination != 0):
                raise ValueError("ROW range")
            if saw_row and current_mode == "UPD" and current_nz == 0:
                raise ValueError("empty UPD row")
            if saw_row and current_mode in ("SPMV", "CONST_MAC") and current_nz == 0:
                empty_rows[selected] += 1
            rows[selected] += 1
            saw_row = True
            current_mode = mode
            current_nz = 0
        elif op == "NZ":
            if selected is None or not saw_row or len(fields) not in (3, 4):
                raise ValueError("NZ fields")
            column_or_imm = integer(fields[1], signed=True)
            value = integer(fields[2], signed=True)
            if current_mode == "CONST_MAC":
                valid_operand = -65536 <= column_or_imm <= 65535
            else:
                valid_operand = 0 <= column_or_imm < 0x20000
            if not valid_operand or not (-0x80000000 <= value < 0x100000000):
                raise ValueError("NZ range")
            if len(fields) == 4:
                tag = integer(fields[3])
                if not 0 <= tag <= 31:
                    raise ValueError("row tag")
            entries[selected] += 1
            current_nz += 1
        else:
            raise ValueError("unknown command")
    if saw_row and current_mode == "UPD" and current_nz == 0:
        raise ValueError("empty UPD row")
    if saw_row and current_mode in ("SPMV", "CONST_MAC") and current_nz == 0:
        empty_rows[selected] += 1
    if rows[0] < 1:
        raise ValueError("stream 0 rows")
    if rows[0] + entries[0] > 4096 or rows[1] + entries[1] > 4096:
        raise ValueError("stream memory")
    operations = [entries[s] + empty_rows[s] for s in (0, 1)]
    total = operations[0] + operations[1]
    if total < 128 or total > MAX_TOTAL_OPS or total % 128:
        raise ValueError("operation count")
    return max(MINIMUM_CHARGE, total), total


def evidence(record):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns()}-{os.getpid()}"
    temporary = EVIDENCE / ("." + name + ".tmp")
    output = EVIDENCE / (name + ".json")
    temporary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    os.replace(temporary, output)


def run_device(program, expected_ops):
    if not DEVICE.is_file() or not os.access(DEVICE, os.X_OK):
        return {"status": "error", "reason": "device unavailable"}, 503
    with tempfile.TemporaryDirectory(prefix="probe-", dir="/tmp") as directory:
        path = Path(directory) / "program.spmv"
        path.write_text(program, encoding="ascii", newline="")
        try:
            process = subprocess.Popen(
                [str(DEVICE), str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = process.communicate(timeout=RUN_TIMEOUT)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
                return {"status": "error", "reason": "run timeout"}, 504
        except OSError as exc:
            return {"status": "error", "reason": "device launch failed", "detail": str(exc)}, 503
        encoded_out = stdout.encode("utf-8", "replace")
        encoded_err = stderr.encode("utf-8", "replace")
        if len(encoded_out) > MAX_BYTES or len(encoded_err) > MAX_BYTES:
            return {"status": "error", "reason": "output limit"}, 413
        if process.returncode != 0:
            return {"status": "error", "reason": "device rejected", "detail": stderr[-400:]}, 422
        lines = stdout.splitlines()
        if not lines:
            return {"status": "error", "reason": "incomplete device result"}, 422
        for line in lines:
            fields = line.split()
            if not fields:
                return {"status": "error", "reason": "unexpected device output"}, 422
            if fields[0] == "CKPT":
                if len(fields) != 5 or not re.fullmatch(r"[0-9]+", fields[1]) or not re.fullmatch(r"[0-9]+", fields[2]) or any(not re.fullmatch(r"[0-9a-fA-F]{8}", fields[i]) for i in (3, 4)):
                    return {"status": "error", "reason": "malformed checkpoint output"}, 422
            elif fields[0] == "DONE":
                if len(fields) != 4 or not re.fullmatch(r"[0-9]+", fields[1]) or any(not re.fullmatch(r"[0-9a-fA-F]{8}", fields[i]) for i in (2, 3)):
                    return {"status": "error", "reason": "malformed completion output"}, 422
            else:
                return {"status": "error", "reason": "unexpected device output"}, 422
        done_lines = [line for line in lines if line.startswith("DONE ")]
        ckpt_lines = [line for line in lines if line.startswith("CKPT ")]
        if len(done_lines) != 1 or lines[-1] != done_lines[0]:
            return {"status": "error", "reason": "incomplete device result"}, 422
        done_fields = done_lines[0].split()
        if int(done_fields[1], 10) != expected_ops:
            return {"status": "error", "reason": "operation count mismatch"}, 422
        if len(ckpt_lines) != expected_ops // 128:
            return {"status": "error", "reason": "checkpoint count mismatch"}, 422
        indices = [int(line.split()[1], 10) for line in ckpt_lines]
        if indices != list(range(len(ckpt_lines))):
            return {"status": "error", "reason": "checkpoint index mismatch"}, 422
        if sum(int(line.split()[2], 10) for line in ckpt_lines) > CYCLE_LIMIT:
            return {"status": "error", "reason": "cycle limit"}, 422
        return {"status": "ok", "output": lines}, 200


load_state()


class Handler(BaseHTTPRequestHandler):
    server_version = "LoopbackProbe/1"

    def log_message(self, *_):
        return

    def auth(self):
        if not TOKEN:
            return True
        return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + TOKEN)

    def reply(self, code, obj):
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path != "/health" or not self.auth():
            self.reply(401, {"status": "rejected", "reason": "authentication"})
            return
        self.reply(200, {"status": "ok", "device_present": DEVICE.is_file(), "remaining": _remaining})

    def do_POST(self):
        global _remaining, _probe_no
        if self.path != "/probe" or not self.auth():
            self.reply(401, {"status": "rejected", "reason": "authentication"})
            return
        number = 0
        charge = 0
        remaining = _remaining
        started = time.monotonic()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BYTES:
                raise ValueError("request size")
            body = json.loads(self.rfile.read(length))
            program = body["program"]
            if not isinstance(program, str) or len(program.encode("utf-8")) > MAX_BYTES:
                raise ValueError("program size")
            charge, expected_ops = validate(program)
        except (KeyError, TypeError, ValueError, UnicodeError) as exc:
            result, code = {"status": "rejected", "reason": str(exc)}, 422
            evidence({"probe": number, "charged": 0, "remaining": remaining, "time": time.time(),
                      "seconds": time.monotonic() - started, "device_sha256": device_sha256(),
                      "status": result["status"], "http": code})
            self.reply(code, result)
            return
        with LOCK:
            if charge > _remaining:
                result, code = {"status": "rejected", "reason": "budget exhausted", "remaining": _remaining}, 429
                evidence({"probe": number, "charged": 0, "remaining": _remaining, "time": time.time(),
                          "seconds": time.monotonic() - started, "device_sha256": device_sha256(),
                          "status": result["status"], "http": code})
                self.reply(code, result)
                return
            _remaining -= charge
            _probe_no += 1
            number, remaining = _probe_no, _remaining
            save_state()
        result, code = run_device(program, expected_ops)
        elapsed = time.monotonic() - started
        evidence({"probe": number, "charged": charge, "remaining": remaining, "time": time.time(),
                  "seconds": elapsed, "device_sha256": device_sha256(),
                  "status": result.get("status"), "http": code})
        result["charged"] = charge
        result["remaining"] = remaining
        result["probe"] = number
        self.reply(code, result)


if __name__ == "__main__":
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    HTTPServer((HOST, PORT), Handler).serve_forever()
