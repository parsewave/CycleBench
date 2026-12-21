#!/usr/bin/env python3
"""Submit a program, print its records and keep an atomic local receipt."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid
from urllib.parse import urlsplit


def request(endpoint, body=None):
    base = urlsplit(os.getenv("PROBE_URL", "http://127.0.0.1:8790"))
    if (base.scheme != "http" or base.netloc != "127.0.0.1:8790"
            or base.path not in ("", "/") or base.query or base.fragment):
        raise ValueError("expected the local probe service")
    headers = {"Content-Type": "application/octet-stream"}
    token = os.getenv("PROBE_TOKEN", "")
    if token:
        headers["Authorization"] = "Bearer " + token
    conn = http.client.HTTPConnection(base.hostname, base.port, timeout=90)
    try:
        conn.request("GET" if body is None else "POST", endpoint, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--program", type=Path)
    group.add_argument("--budget", action="store_true")
    group.add_argument("--health", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("/app/results"))
    args = parser.parse_args()
    if not args.program:
        code, reply = request("/health" if args.health else "/budget")
        print(json.dumps(reply))
        return int(code != 200)
    with args.program.open("rb") as f:
        data = f.read(1048577)
    if not 0 < len(data) <= 1048576:
        raise ValueError("expected 1..1048576 bytes")
    args.out.mkdir(exist_ok=True, parents=True)
    code, receipt = request("/run", data)
    if "probe" not in receipt:
        raise ValueError(receipt.get("error", "missing receipt"))
    if receipt["input_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("program digest mismatch")
    output = receipt.pop("output") or ""
    folder = args.out / f'probe-{receipt["probe"]}-{uuid.uuid4().hex}'
    temp = Path(tempfile.mkdtemp(dir=args.out, prefix=".pending-"))
    (temp / "input.wprog").write_bytes(data)
    (temp / "output.txt").write_bytes(output.encode("ascii"))
    (temp / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    temp.rename(folder)
    print(f'{folder}  charged {receipt["charged"]}  remaining {receipt["remaining"]} operations',
          file=sys.stderr)
    if code != 200:
        raise ValueError(receipt["error"])
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, http.client.HTTPException) as e:
        sys.exit(str(e))
