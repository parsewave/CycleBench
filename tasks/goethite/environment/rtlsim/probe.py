#!/usr/bin/env python3
"""Submit a program, or query the free health and operation-budget endpoints."""
import argparse
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlsplit


def request(path, data=None):
    url = urlsplit(os.getenv("PROBE_URL", "http://127.0.0.1:8790"))
    if (url.scheme, url.hostname, url.port) != ("http", "127.0.0.1", 8790):
        raise SystemExit("Expected the loopback probe URL")
    token = os.getenv("PROBE_TOKEN", "")
    headers = {"Authorization": "Bearer " + token} if token else {}
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=90)
    try:
        conn.request("GET" if data is None else "POST", path, body=data, headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def save(root, data, receipt):
    root.mkdir(exist_ok=True, parents=True)
    name = f"probe-{receipt['probe']:08d}"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / name
        folder.mkdir()
        (folder / "program.txt").write_bytes(data)
        (folder / "output.txt").write_bytes(receipt["output"].encode("ascii"))
        (folder / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
        dest = root / name
        if dest.exists():
            dest = root / (name+"-"+Path(tmp).name)
        folder.rename(dest)
        return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--health", action="store_true")
    mode.add_argument("--budget", action="store_true")
    mode.add_argument("program", nargs="?", help="program file or - for stdin")
    parser.add_argument("--out", type=Path, default=Path("/app/results"))
    args = parser.parse_args()
    if args.program is None:
        code, result = request("/budget" if args.budget else "/health")
        print(json.dumps(result))
        return 0 if code == 200 else 1
    data = sys.stdin.buffer.read() if args.program == "-" else Path(args.program).read_bytes()
    code, result = request("/run", data)
    if "probe" in result:
        folder = save(args.out, data, result)
        sys.stdout.write(result["output"])
        print(f"{folder}  {result['status']}  charged {result['charged']} operations, "
              f"{result['remaining']} remaining", file=sys.stderr)
    if "error" in result:
        print(result["error"], file=sys.stderr)
    return 0 if code == 200 and result.get("status") == "done" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, http.client.HTTPException):
        sys.exit("Probe connection, response or file error. Check --budget before retrying.")
