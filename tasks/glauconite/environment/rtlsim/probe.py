#!/usr/bin/env python3
"""Submit an assembly file or query the remaining operation budget."""
import argparse
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlsplit


def request(path, data=None):
    url = urlsplit(os.environ.get("PROBE_URL", "http://127.0.0.1:8790"))
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port:
        raise ValueError("expected loopback PROBE_URL")
    headers = {"Content-Type": "application/octet-stream"}
    token = os.environ.get("PROBE_TOKEN", "")
    if token:
        headers["Authorization"] = "Bearer " + token
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=60)
    try:
        conn.request("GET" if data is None else "POST", path, data, headers)
        res = conn.getresponse()
        if res.status != 200:
            raise OSError("HTTP %d" % res.status)
        return json.loads(res.read())
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--health", action="store_true")
    action.add_argument("--budget", action="store_true")
    action.add_argument("program", nargs="?", type=Path)
    parser.add_argument("--results", type=Path, default=Path("/app/results"))
    args = parser.parse_args()
    if args.program is None:
        print(json.dumps(request("/health" if args.health else "/budget")))
        return 0
    data = args.program.read_bytes()
    if not 0 < len(data) <= 1048576:
        parser.error("input must contain 1..1048576 bytes")
    args.results.mkdir(parents=True, exist_ok=True)
    receipt = request("/run", data)
    output = receipt.pop("output")
    dest = args.results / str(receipt["probe"])
    staging = Path(tempfile.mkdtemp(dir=args.results, prefix=".pending-"))
    (staging / "program.asm").write_bytes(data)
    (staging / "output.txt").write_bytes(output.encode("ascii"))
    (staging / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    staging.rename(dest)
    sys.stdout.write(output)
    print(f"{dest} {receipt['status']} charged={receipt['charged']} "
          f"remaining={receipt['remaining']} operations", file=sys.stderr)
    return int(receipt["status"] != "ok")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, http.client.HTTPException) as exc:
        sys.exit(f"probe failed ({type(exc).__name__})")
