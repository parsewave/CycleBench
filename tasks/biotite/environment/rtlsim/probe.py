#!/usr/bin/env python3
import argparse
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


def read_program(path):
    if path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="ascii", newline="") as stream:
        return stream.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prog", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise SystemExit("--out must be a new directory")
    try:
        program = read_program(args.prog)
    except (OSError, UnicodeError) as exc:
        raise SystemExit(str(exc)) from exc
    base = os.environ.get("PROBE_URL", "http://127.0.0.1:8790").rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.port != 8790 or parsed.path not in ("", "/"):
        raise SystemExit("PROBE_URL must be loopback port 8790")
    request = urllib.request.Request(
        base + "/probe",
        data=json.dumps({"program": program}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    token = os.environ.get("PROBE_TOKEN", "")
    if token:
        request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=135) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            result = json.loads(exc.read())
        except (ValueError, TypeError):
            result = {"status": "error", "http": exc.code}
    except (OSError, ValueError) as exc:
        result = {"status": "error", "reason": str(exc)}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="result-", dir=str(output.parent)))
    (temporary / "result.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
