#!/usr/bin/env python3
"""Check or submit a texture program."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import urlsplit

MAX_BYTES = 1048576
NAME = r"[A-Za-z_][A-Za-z_0-9]{0,63}"
INT = r"(?:[0-9]{1,8}|0[xX][a-fA-F0-9]{1,8})"
RULES = {
    **dict.fromkeys("ADD SUB AND OR XOR MUL LODCALC".split(), "rrr"),
    "ADDI": "rri", "SHLI": "rrh", "SHRI": "rrh", "LUI": "ru",
    "BEQ": "rrl", "BNE": "rrl", "BLT": "rrl", "JMP": "l",
    "QPACK": "qrr", "QADD": "qqq", "QMUL": "qqq", "QMAD": "qqq",
    "QREDUCE": "rq", "SAMPLE": "rrsmf", "QSAMPLE": "qrsmf",
    "FENCE": "", "HALT": "",
}
FIELDS = {"i": (-2048, 2047), "h": (0, 31), "u": (0, 65535),
          "s": (0, 3), "m": (0, 7), "t": (0, 15), "p": (0, 8191)}
PATTERNS = {"r": r"r(?:[0-9]|1[0-5])", "q": r"q[0-7]", "l": NAME,
            "f": "NEAR|BILIN|TRILIN|ANISO", "v": "VIRT=[01]",
            "w": "WRAP=(?:WRAP|CLAMP)", "z": r"(?:0[xX])?[0-9a-fA-F]{1,8}"}


def check(condition, message="invalid program"):
    if not condition:
        raise ValueError(message)


def number(value, low, high):
    check(re.fullmatch(("-?" if low < 0 else "") + INT, value))
    n = int(value, 16 if "x" in value.lower() else 10)
    check(low <= n <= high)
    return n


def operands(tokens, rules):
    fields = rules.get(tokens[0])
    check(fields is not None and len(fields) + 1 == len(tokens))
    for field, value in zip(fields, tokens[1:]):
        if field in FIELDS:
            number(value, *FIELDS[field])
        else:
            check(re.fullmatch(PATTERNS[field], value))


def validate(data):
    check(0 < len(data) <= MAX_BYTES, "invalid byte length")
    check(not re.search(rb"[^\x20-\x7e\t\r\n]|\r(?!\n)", data), "invalid ASCII input")
    current = -1
    code = [[], []]
    labels = [{}, {}]
    loops = []
    first = True
    for lineno, line in enumerate(data.decode("ascii").split("\n"), 1):
        t = line.partition("#")[0].split()
        if not t:
            continue
        try:
            if first and t == ["TEXMAP"]:
                first = False
                continue
            first = False
            if t[0] == "STREAM":
                check(not loops and current < 1 and t == ["STREAM", str(current + 1)])
                current += 1
                continue
            if current < 0:
                operands(t, {"SURF": "svw", "ZMASK": "smz", "PTMAP": "smttp"})
                continue
            stream = code[current]
            if t[0].endswith(":"):
                name = t.pop(0)[:-1]
                check(not loops and re.fullmatch(NAME, name) and name not in labels[current])
                labels[current][name] = len(stream)
                if not t:
                    continue
                check(t[0] not in ("REPEAT", "ENDREP"))
            if t[0] == "REPEAT":
                check(len(t) == 2 and len(loops) < 16)
                loops.append((len(stream), number(t[1], 1, 1024)))
            elif t[0] == "ENDREP":
                check(len(t) == 1 and loops)
                start, n = loops.pop()
                check(start < len(stream) and start + (len(stream)-start)*n <= 1024)
                stream.extend(stream[start:] * (n-1))
            else:
                operands(t, RULES)
                check(len(stream) < 1024)
                stream.append(t)
        except ValueError:
            raise ValueError(f"invalid program at line {lineno}") from None
    check(current == 1 and not loops, "incomplete program")
    for s, stream in enumerate(code):
        check(stream and stream[-1] == ["HALT"], "each stream must end in HALT")
        check(all(pc < len(stream) for pc in labels[s].values()), "dangling label")
        for pc, t in enumerate(stream):
            if t[0] in ("BEQ", "BNE", "BLT", "JMP"):
                target = labels[s].get(t[-1])
                check(target is not None, "undefined label")
                check(t[0] == "JMP" or -512 <= target-pc <= 511, "branch out of range")


def request(path, data=None):
    url = urlsplit(os.getenv("PROBE_URL", "http://127.0.0.1:8790"))
    check(url.scheme == "http" and url.hostname == "127.0.0.1" and url.port == 8790,
          "expected loopback PROBE_URL")
    headers = {}
    token = os.environ.get("PROBE_TOKEN", "")
    if token:
        headers["Authorization"] = "Bearer " + token
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=120)
    try:
        conn.request("GET" if data is None else "POST", path, body=data, headers=headers)
        response = conn.getresponse()
        reply = json.loads(response.read())
        check(response.status == 200, reply.get("error", "service error"))
        return reply
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", nargs="?", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--budget", action="store_true")
    args = parser.parse_args()
    if args.budget:
        check(args.program is None, "--budget takes no file")
        print(json.dumps(request("/budget")))
        return 0
    check(args.program is not None, "supply a program")
    with args.program.open("rb") as src:
        data = src.read(MAX_BYTES+1)
    validate(data)
    if args.check:
        print("OK")
        return 0
    receipt = request("/run", data)
    check(hashlib.sha256(data).hexdigest() == receipt["program_sha256"], "wrong program")
    output = receipt.pop("output")
    root = Path("/app/results")
    root.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    (stage / "program.txt").write_bytes(data)
    (stage / "output.txt").write_text(output)
    (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    folder = root / str(receipt["probe"])
    stage.rename(folder)
    print(output, end="")
    print(f"{folder} charged={receipt['charged']} remaining={receipt['remaining']}", file=sys.stderr)
    if receipt["status"] in ("TIMEOUT", "FAILED"):
        print(receipt["status"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, http.client.HTTPException) as exc:
        sys.exit(str(exc))
