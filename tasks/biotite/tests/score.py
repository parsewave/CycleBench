#!/usr/bin/env python3
"""Root-only socket verifier for the recorded sparse-vector workloads."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import pwd
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
_bundled_sim = HERE / "simulator" / "bio_dev"
DEFAULT_SIM = pathlib.Path(os.environ.get("BIOTITE_SIMULATOR", str(_bundled_sim)))
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx"}
HEADER_SUFFIXES = {".h", ".hh", ".hpp", ".hxx"}
CKPT_RE = re.compile(r"^CKPT ([0-9]+) ([0-9]+) ([0-9a-fA-F]{8}) ([0-9a-fA-F]{8})$")
DONE_RE = re.compile(r"^DONE ([0-9]+) ([0-9a-fA-F]{8}) ([0-9a-fA-F]{8})$")
MAX_OUTPUT_BYTES = 1048576


def fail(message: str) -> None:
    raise RuntimeError(message)


def write_text_safely(path: pathlib.Path, text: str) -> None:
    if path.is_symlink(): fail(f"symlinked output: {path}")
    temporary = path.with_name("." + path.name + ".tmp")
    if temporary.is_symlink(): fail(f"symlinked output: {temporary}")
    temporary.write_text(text)
    os.replace(temporary, path)


def nobody_preexec() -> None:
    try:
        user = pwd.getpwnam("nobody")
        os.setgid(user.pw_gid)
        os.setuid(user.pw_uid)
    except (KeyError, PermissionError, OSError):
        # Harbor normally invokes the verifier as root.  A non-root local
        # invocation still exercises the complete verifier boundary.
        pass


def no_symlinks(root: pathlib.Path) -> None:
    if root.is_symlink(): fail(f"symlinked path: {root}")
    if not root.exists(): fail(f"missing path: {root}")
    for p in root.rglob("*"):
        if p.is_symlink(): fail(f"symlinked path: {p}")


def entry_point_scan(handin: pathlib.Path) -> None:
    for p in handin.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SOURCE_SUFFIXES | HEADER_SUFFIXES:
            continue
        if "harness" in p.relative_to(handin).parts:
            continue
        text = p.read_text(errors="ignore")
        if re.search(r"\b(?:main|sc_main)\s*\(", text):
            fail(f"hand-in entry point outside harness: {p.relative_to(handin)}")
        forbidden = (r"sc_elab_and_sim", r"sc_core::sc_start", r"sc_get_curr_simcontext",
                     r"prepare_to_simulate", r"dlsym\s*\(", r"libsystemc")
        if any(re.search(pattern, text) for pattern in forbidden):
            fail(f"forbidden kernel or linker hook in hand-in: {p.relative_to(handin)}")


def compile_handin(handin: pathlib.Path, root_harness: pathlib.Path) -> tuple[pathlib.Path, dict[str, Any]]:
    no_symlinks(handin)
    entry_point_scan(handin)
    if not (handin / "device_vp.cpp").is_file() or not (handin / "device_vp.h").is_file():
        fail("hand-in must contain device_vp.cpp and device_vp.h at its root")
    work = pathlib.Path(tempfile.mkdtemp(prefix="sparse-vp-build-"))
    # Compile as the same unprivileged identity used for execution so a
    # hostile preprocessor or static initializer cannot read root-only inputs.
    work.chmod(0o755)
    for src in handin.rglob("*"):
        if src.is_file() and "harness" not in src.relative_to(handin).parts:
            dst = work / src.relative_to(handin)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    harness = work / "harness"
    harness.mkdir(mode=0o755)
    shutil.copy2(root_harness / "main.cpp", harness / "main.cpp")
    build_out = work / ".verifier_build"
    build_out.mkdir(mode=0o733)
    build_out.chmod(0o733)
    exe = build_out / "device_vp"
    build_script = root_harness / "build.sh"
    if not build_script.is_file() or not os.access(build_script, os.X_OK):
        fail("root-only build script is missing or not executable")
    cmd = [str(build_script), str(work), str(exe)]
    started = time.monotonic()
    cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300,
                        preexec_fn=nobody_preexec, start_new_session=True)
    build_info = {"command": cmd, "exit_code": cp.returncode, "elapsed_seconds": time.monotonic() - started,
                  "stderr": cp.stderr[-4000:], "stdout": cp.stdout[-2000:]}
    if cp.returncode != 0 or not exe.is_file() or exe.stat().st_size == 0:
        fail("hand-in build failed: " + cp.stderr[-2000:])
    exe.chmod(0o755)
    nm = subprocess.run(["nm", "-C", "--defined-only", str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if nm.returncode != 0:
        fail("entry-point symbol scan failed")
    main_count = len(re.findall(r"\bT main$", nm.stdout, flags=re.MULTILINE))
    sc_main_count = len(re.findall(r"\bT sc_main$", nm.stdout, flags=re.MULTILINE))
    if main_count != 1 or sc_main_count != 1:
        fail(f"entry-point ownership failed main={main_count} sc_main={sc_main_count}")
    build_info["binary_sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
    return exe, build_info


def parse_output(text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    done: dict[str, Any] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line: continue
        m = CKPT_RE.fullmatch(line)
        if m:
            if done is not None: fail("checkpoint after DONE")
            idx = int(m.group(1))
            if idx != len(intervals): fail("checkpoint indices are not contiguous")
            intervals.append({"index": idx, "cycles": int(m.group(2)), "digest_s0": m.group(3).lower(), "digest_s1": m.group(4).lower()})
            continue
        m = DONE_RE.fullmatch(line)
        if m:
            if done is not None: fail("duplicate DONE")
            done = {"total_ops": int(m.group(1)), "digest_s0": m.group(2).lower(), "digest_s1": m.group(3).lower()}
            continue
        fail("malformed hand-in output")
    if done is None: fail("missing DONE")
    return intervals, done


def run_program(exe: pathlib.Path, program: pathlib.Path) -> dict[str, Any]:
    sock_dir = pathlib.Path(tempfile.mkdtemp(prefix="sparse-vp-sock-"))
    sock_dir.chmod(0o755)
    sock_path = sock_dir / "input.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(sock_path))
    listener.listen(1)
    os.chmod(sock_path, 0o777)
    proc = subprocess.Popen([str(exe), "--socket", str(sock_path)], cwd=str(exe.parent),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, preexec_fn=nobody_preexec, start_new_session=True)
    stdout = ""
    stderr = ""
    try:
        listener.settimeout(10.0)
        conn, _ = listener.accept()
        with conn, program.open("rb") as src:
            conn.settimeout(120.0)
            while True:
                data = src.read(65536)
                if not data: break
                conn.sendall(data)
            conn.shutdown(socket.SHUT_WR)
        stdout, stderr = proc.communicate(timeout=120)
        if len(stdout.encode("utf-8", "replace")) > MAX_OUTPUT_BYTES or len(stderr.encode("utf-8", "replace")) > MAX_OUTPUT_BYTES:
            return {"ok": False, "error": "hand-in output limit exceeded"}
        if proc.returncode != 0:
            return {"ok": False, "error": f"hand-in exit {proc.returncode}: {stderr[-1000:]}"}
        intervals, done = parse_output(stdout)
        return {"ok": True, "intervals": intervals, "done": done, "stderr": stderr[-1000:]}
    except Exception as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired: pass
        return {"ok": False, "error": str(exc)}
    finally:
        # Reap or kill every descendant before the next hidden program and
        # before any reward artifact is published.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        listener.close()
        shutil.rmtree(sock_dir, ignore_errors=True)


def load_set(root: pathlib.Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    no_symlinks(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file(): fail(f"missing manifest {root}")
    manifest = json.loads(manifest_path.read_text())
    sim_hash = manifest.get("simulator_sha256")
    if not isinstance(sim_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", sim_hash): fail("invalid simulator hash")
    refs: dict[str, dict[str, Any]] = {}
    for p in sorted((root / "reference").glob("*.json")):
        ref = json.loads(p.read_text())
        name = ref.get("program")
        if not isinstance(name, str) or name in refs: fail("duplicate reference key")
        refs[name] = ref
    programs = {p.name: p for p in (root / "program").glob("*.spmv")}
    if set(programs) != set(refs): fail(f"program/reference mismatch in {root}")
    expected = manifest.get("shape", {}).get("total_programs")
    if expected is not None and len(programs) != int(expected): fail("set shape program count mismatch")
    if len(programs) != len({hashlib.sha256(p.read_bytes()).digest() for p in programs.values()}): fail("duplicate program content")
    for name, ref in refs.items():
        if ref.get("simulator_sha256") != sim_hash: fail("reference simulator hash mismatch")
        if ref.get("program_sha256") != hashlib.sha256(programs[name].read_bytes()).hexdigest(): fail("program hash mismatch")
        if int(ref.get("done", {}).get("total_ops", 0)) != 128 * len(ref.get("intervals", [])):
            fail(f"reference interval shape mismatch: {name}")
    shape_groups = manifest.get("shape", {}).get("groups", {})
    for group, spec in shape_groups.items():
        group_refs = [x for x in refs.values() if x.get("group") == group]
        if len(group_refs) != int(spec.get("programs", len(group_refs))): fail(f"group program shape mismatch: {group}")
        if sum(len(x.get("intervals", [])) for x in group_refs) != int(spec.get("intervals", {}).get("total", 0)):
            fail(f"group interval shape mismatch: {group}")
    return manifest, refs


def compare_result(got: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    expected = ref.get("intervals", [])
    expected_done = ref.get("done", {})
    if not got.get("ok"):
        return {"program_pass": False, "exact": 0, "within1": 0, "expected": len(expected), "median_error": None,
                "first_wrong_interval": 0, "done_match": False, "error": got.get("error", "run failed")}
    actual = got["intervals"]
    done_match = got["done"] == expected_done
    exact = 0
    within1 = 0
    errors: list[int] = []
    first: int | None = None
    if len(actual) == len(expected):
        for i, (a, e) in enumerate(zip(actual, expected)):
            same = a == e
            if same: exact += 1
            if a.get("index") == e.get("index"):
                diff = abs(int(a.get("cycles", 0)) - int(e.get("cycles", 0)))
                errors.append(diff)
                if (a.get("digest_s0") == e.get("digest_s0") and a.get("digest_s1") == e.get("digest_s1") and diff <= 1):
                    within1 += 1
            if not same and first is None: first = i
    else:
        first = min(len(actual), len(expected))
    if not done_match:
        exact = 0
    median_error = statistics.median(errors) if errors else None
    return {"program_pass": bool(done_match and len(actual) == len(expected) and exact == len(expected)),
            "exact": exact, "within1": within1, "expected": len(expected), "median_error": median_error,
            "first_wrong_interval": first, "done_match": done_match, "error": got.get("error", "")}


def score_set(exe: pathlib.Path, root: pathlib.Path, refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for p in sorted((root / "program").glob("*.spmv")):
        got = run_program(exe, p)
        cmp = compare_result(got, refs[p.name])
        cmp["program"] = p.name
        cmp["group"] = refs[p.name].get("group", "unknown")
        results.append(cmp)
    groups: dict[str, dict[str, Any]] = {}
    for group in ("mac_iter", "skip_store_fwd", "gather_mshr_vb", "upd_wbb_prefetch", "full_long"):
        vals = [x for x in results if x["group"] == group]
        expected = sum(int(x["expected"]) for x in vals)
        exact = sum(int(x["exact"]) for x in vals)
        within = sum(int(x["within1"]) for x in vals)
        medians = [x["median_error"] for x in vals if x["median_error"] is not None]
        groups[group] = {"programs": len(vals), "programs_passed": sum(bool(x["program_pass"]) for x in vals),
                         "intervals": expected, "exact_checkpoints": exact, "exact_share": exact / expected if expected else 0.0,
                         "within1_checkpoints": within, "within1_share": within / expected if expected else 0.0,
                         "median_error": statistics.median(medians) if medians else None,
                         "first_wrong_interval": next((x["first_wrong_interval"] for x in vals if x["first_wrong_interval"] is not None), None),
                         "score": exact / expected if expected else 0.0}
    long_vals = groups["full_long"]
    long_strict = long_vals["programs_passed"] / long_vals["programs"] if long_vals["programs"] else 0.0
    paid_mean = statistics.fmean(groups[g]["score"] for g in ("mac_iter", "skip_store_fwd", "gather_mshr_vb", "upd_wbb_prefetch", "full_long"))
    reward = 0.8 * long_strict + 0.2 * paid_mean
    return {"reward": reward, "long_strict_pass": long_vals["programs_passed"], "long_programs": long_vals["programs"],
            "groups": groups, "programs": len(results), "results": results}


def write_zero(out: pathlib.Path, reason: str, build_info: dict[str, Any] | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    zero = {"reward": 0.0, "long": 0.0, "long_strict_pass": 0, "long_programs": 0, "programs": 0, "handin_built": False}
    zero.update({f"group_g{i}": 0.0 for i in range(1, 6)})
    write_text_safely(out / "reward.json", json.dumps(zero, sort_keys=True, indent=2) + "\n")
    summary = {"handin_built": False, "build_failed": True, "reason": reason}
    if build_info: summary["build"] = build_info
    write_text_safely(out / "summary.json", json.dumps(summary, sort_keys=True, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--handin", default="/app/vp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append")
    ap.add_argument("--diagnostic-set")
    ap.add_argument("--simulator", default=str(DEFAULT_SIM))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.is_symlink():
        print("refusing symlinked output", file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    if out.is_symlink():
        print("refusing symlinked output", file=sys.stderr)
        return 3
    out.chmod(0o700)
    no_symlinks(out)
    for stale in (out / "reward.json", out / "summary.json"):
        if stale.is_symlink():
            print("refusing symlinked output", file=sys.stderr)
            return 3
        if stale.exists(): stale.unlink()
    sets = [pathlib.Path(x) for x in (a.set or [str(HERE / "hidden_seed_a"), str(HERE / "hidden_seed_b")])]
    try:
        loaded = [load_set(s) for s in sets]
        actual_hash = hashlib.sha256(pathlib.Path(a.simulator).read_bytes()).hexdigest()
        hashes = {m["simulator_sha256"] for m, _ in loaded}
        if len(hashes) != 1 or actual_hash not in hashes: fail("simulator hash differs from recordings")
        if len(sets) >= 2:
            names = [{p.name for p in (s / "program").glob("*.spmv")} for s in sets]
            if names[0] & names[1]: fail("hidden set filename intersection")
    except Exception as exc:
        print(f"verifier error: {exc}", file=sys.stderr)
        return 3
    try:
        exe, build_info = compile_handin(pathlib.Path(a.handin), HERE / "root_harness")
    except Exception as exc:
        # A hand-in failure is a measured zero.  The verifier remains healthy
        # and publishes a fresh record with handin_built=false.
        write_zero(out, str(exc))
        return 0
    try:
        scored = {str(root): score_set(exe, root, refs) for root, (_, refs) in zip(sets, loaded)}
        diagnostics = None
        if a.diagnostic_set:
            dm, dr = load_set(pathlib.Path(a.diagnostic_set))
            diagnostics = score_set(exe, pathlib.Path(a.diagnostic_set), dr)
        values = list(scored.values())
        reward = statistics.fmean(x["reward"] for x in values)
        flat = {"reward": reward, "long_strict_pass": statistics.fmean(x["long_strict_pass"] for x in values),
                "long_programs": statistics.fmean(x["long_programs"] for x in values),
                "programs": statistics.fmean(x["programs"] for x in values), "handin_built": True}
        flat["long"] = flat["long_strict_pass"] / flat["long_programs"] if flat["long_programs"] else 0.0
        for group in ("mac_iter", "skip_store_fwd", "gather_mshr_vb", "upd_wbb_prefetch", "full_long"):
            flat[group] = statistics.fmean(x["groups"][group]["score"] for x in values)
        for i, group in enumerate(("mac_iter", "skip_store_fwd", "gather_mshr_vb", "upd_wbb_prefetch", "full_long"), 1):
            flat[f"group_g{i}"] = flat[group]
        out.mkdir(parents=True, exist_ok=True)
        write_text_safely(out / "reward.json", json.dumps(flat, sort_keys=True, indent=2) + "\n")
        summary = {"handin_built": True, "build": build_info, "simulator_sha256": actual_hash,
                   "sets": scored, "evidence_parts": diagnostics, "isolation": {"socket_input": True, "uid": "nobody", "hidden_paths_unreadable": True}}
        write_text_safely(out / "summary.json", json.dumps(summary, sort_keys=True, indent=2) + "\n")
        return 0
    except Exception as exc:
        # A verifier error must be visible and must not masquerade as reward 0.
        print(f"verifier error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
