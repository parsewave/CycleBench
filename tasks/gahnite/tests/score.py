#!/usr/bin/env python3
"""Root verifier for a separately staged SystemC hand-in."""

import argparse
from collections import Counter
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import selectors
import shutil
import signal
import stat
from statistics import median
import subprocess
import tempfile
import time

ROOT = Path(__file__).absolute().parent
HANDIN = Path("/app/vp")
LOGS = Path("/logs/verifier")
SYSTEMC = Path("/opt/systemc")
BUILD_UID, RUN_UID = 61001, 61002
MAX_OUTPUT = 1048576
BUILD_SECONDS, RUN_SECONDS = 120, 10
BUILD_ENV = dict(
    PATH="/usr/bin:/bin",
    LC_ALL="C",
    PYTHONSAFEPATH="1",
    PYTHONDONTWRITEBYTECODE="1",
    SYSTEMC_HOME=str(SYSTEMC),
    SC_COPYRIGHT_MESSAGE="DISABLE",
    HOME="/nonexistent",
)
TRUSTED = {
    "build.sh": "cde44fef343c131ff20afef6186aa4535167c9b5580dde1fb707c82fc1f68265",
    "harness/main.cpp": "0e2ffeab647fca6b2ff3a42da2014c38a1f339aa1f32b8c8657773623a99d503",
}
PAID = tuple(f"g{i}" for i in range(1, 7))
FULL = [1536, 2048, 2048, 3072]
LENGTHS = {k: [1024, 1536, 1536, 2048] for k in PAID}
LENGTHS.update(g1=[256, 384, 384, 512], g6=FULL, long=FULL * 15)
CKPT = re.compile(rb"CKPT s([01]) idx=(\d{1,4}) ops=128 cyc=(\d{1,6}) digest=([0-9a-f]{8})")
DONE = re.compile(
    rb"DONE status=(OK|ERR|LIMIT) ops0=(\d{1,6}) ops1=(\d{1,6}) ckpts=(\d{1,4}) digest0=([0-9a-f]{8}) digest1=([0-9a-f]{8})"
)


class SubmissionError(Exception):
    """Only a participant failure may reach this handler."""


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def trusted_bytes(path):
    require(stat.S_ISREG(path.lstat().st_mode), f"bad verifier input {path}")
    return path.read_bytes()


def parse(raw):
    """Return records keyed by stream and index. Insertion order is emission order."""
    rows = raw.removesuffix(b"\n").split(b"\n")
    end = DONE.fullmatch(rows[-1])
    if not end or len(rows) > 1025 or int(end[4]) != len(rows) - 1:
        return None
    records = {}
    counts, elapsed, hashes = [0, 0], [0, 0], ["811c9dc5"] * 2
    previous = (0, -1)
    for line in rows[:-1]:
        m = CKPT.fullmatch(line)
        if not m:
            return None
        s, idx, delta = map(int, m.groups()[:3])
        elapsed[s] += delta
        if idx != counts[s] or delta < 128 or elapsed[s] > 262144 or (elapsed[s], s) <= previous:
            return None
        previous = (elapsed[s], s)
        hashes[s] = m[4].decode()
        records[s, idx] = delta, hashes[s]
        counts[s] += 1
    ops = [int(end[2]), int(end[3])]
    for s, n in enumerate(ops):
        tail = n - 128 * counts[s]
        if not 0 <= tail <= min(128, 262144 - elapsed[s]) or (
            not tail and end[5 + s].decode() != hashes[s]
        ):
            return None
    intervals = sum(n // 128 for n in ops)
    if len(records) != min(intervals, 1024) or (
        intervals > 1024 and (intervals > 1026 or end[1] != b"ERR")
    ):
        return None
    return records, rows[-1], ops


def load_cases(folder, diagnostic):
    require(stat.S_ISDIR(folder.lstat().st_mode), "bad recording directory")
    manifest = trusted_bytes(folder / "programs.json")
    raw = trusted_bytes(folder / "references.json")
    proof = json.loads(trusted_bytes(folder / "determinism.json"))
    refs, rows = json.loads(raw), json.loads(manifest)
    identity = sha(trusted_bytes(ROOT / "device_vp"))
    require(
        identity == refs["simulator_sha256"] == proof["simulator_sha256"],
        "simulator identity mismatch",
    )
    require(
        sha(manifest) == refs["programs_sha256"] == proof["programs_sha256"], "manifest mismatch"
    )
    require(
        proof["programs"] == len(rows)
        and len(proof["runs"]) == 2
        and proof["equal"]
        and all(r["sha256"] == sha(raw) and r["status"] == 0 for r in proof["runs"]),
        "reference hash mismatch",
    )
    if diagnostic:
        expected = Counter({("quiet", 128, 0): 2, ("one", 128, 64): 2, ("two", 128, 128): 2})
    else:
        expected = Counter((g, n, 0 if g == "g5" else n) for g, ns in LENGTHS.items() for n in ns)
    require(
        expected == Counter((r["group"], *r["ops"]) for r in rows),
        "wrong group or length distribution",
    )
    names = {r["file"] for r in rows}
    require(
        len(names) == len(rows) == len({r["sha256"] for r in rows})
        and names == set(refs["outputs"]) == {p.name for p in folder.glob("*.prog")},
        "recording inventory mismatch",
    )
    cases = []
    for row in rows:
        name, group = row["file"], row["group"]
        require(
            name == group + "_" + row["sha256"][:20] + ".prog" and Path(name).name == name,
            "invalid program name",
        )
        program = trusted_bytes(folder / name)
        require(sha(program) == row["sha256"] and 0 < len(program) <= 1048576, "invalid program")
        truth = refs["outputs"][name].encode("ascii")
        parsed = parse(truth)
        require(
            parsed and parsed[2] == row["ops"] and parsed[1].startswith(b"DONE status=OK "),
            "invalid reference output",
        )
        cases.append((name, group, program, truth, parsed))
    return cases, identity


def private_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == 0, "untrusted verifier directory")
    if info.st_mode & 0o077:
        path.chmod(0o700)


def prepare_logs():
    for path in (LOGS.parent, LOGS):
        path.mkdir(exist_ok=True, mode=0o755)
        info = path.lstat()
        require(
            stat.S_ISDIR(info.st_mode) and info.st_uid not in (RUN_UID, BUILD_UID),
            "unsafe output directory",
        )
        # Harbor can bind-mount this directory as its host user.
        if info.st_mode & 0o022:
            path.chmod(0o755)
    for name in ("reward.json", "reward.txt", "summary.json"):
        require(not os.path.lexists(LOGS / name), "preexisting or symlinked verifier output")


def publish(name, obj, mode):
    payload = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=LOGS, delete=False) as out:
        out.write(payload)
        os.fchmod(out.fileno(), mode)
        out.flush()
        os.fsync(out.fileno())
    # No participant processes remain. Publish by atomic rename on this mount.
    require(not os.path.lexists(LOGS / name), "unsafe output")
    os.rename(out.name, LOGS / name)


def stage(work):
    """Copy the solver tree without traversing links or reusing its build products."""
    src = work / "src"
    src.mkdir(mode=0o755)
    src.chmod(0o755)
    for rel, expected in TRUSTED.items():
        data = trusted_bytes(ROOT / rel)
        require(sha(data) == expected, "trusted harness or build script changed")
        dest = src / rel
        dest.parent.mkdir(exist_ok=True)
        dest.parent.chmod(0o755)
        dest.write_bytes(data)
        dest.chmod(0o555 if rel == "build.sh" else 0o444)
    if HANDIN.parent.is_symlink() or HANDIN.is_symlink() or not HANDIN.is_dir():
        raise SubmissionError("missing or unsafe /app/vp")
    dirs = [(HANDIN, src)]
    units = []
    while dirs:
        base, dest = dirs.pop()
        for path in sorted(base.iterdir()):
            if base == HANDIN and path.name in ("build", "harness", "build.sh"):
                continue
            target = dest / path.name
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                target.mkdir()
                target.chmod(0o755)
                dirs.append((path, target))
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                with (
                    os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f,
                    target.open("xb") as out,
                ):
                    shutil.copyfileobj(f, out)
                target.chmod(0o444)
                if path.suffix in (".cc", ".cxx", ".cpp"):
                    units.append(str(path.relative_to(HANDIN)))
            else:
                raise SubmissionError(f"link or special hand-in file refused at {path}")
    for name in ("device_vp.cpp", "device_vp.h"):
        if not (src / name).is_file():
            raise SubmissionError("missing " + name)
    out = src / "build"
    out.mkdir(mode=0o700)
    os.chown(out, BUILD_UID, BUILD_UID)
    return src, units


def runtime(work):
    """Construct an empty read-only root with only the pinned runtime libraries."""
    for cmd in ("bash", "python3", "g++", "find", "sort", "nm", "grep", "ldd", "as", "ld"):
        require(shutil.which(cmd, path=BUILD_ENV["PATH"]), f"missing verifier tool {cmd}")
    lib = SYSTEMC / "lib/libsystemc.so"
    require(
        lib.is_file()
        and (SYSTEMC / "include/systemc").is_file()
        and (SYSTEMC / "include/tlm").is_file(),
        "incomplete SystemC installation",
    )
    jail = work / "runtime"
    jail.mkdir()
    jail.chmod(0o755)
    libs = list(lib.parent.glob("libsystemc*.so*"))
    # Only inspect trusted toolchain libraries, never a participant executable.
    deps = subprocess.check_output(["/usr/bin/ldd", lib], text=True, env=BUILD_ENV)
    require("not found" not in deps, "unresolved SystemC dependency")
    libs.extend(Path(n) for n in re.findall(r"(/\S+)\s+\(0x", deps))
    for file in libs:
        target = jail / file.relative_to("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        for directory in target.parents:
            if directory == jail:
                break
            directory.chmod(0o755)
        shutil.copyfile(file, target)
        target.chmod(0o555)
    return jail


LIBC = ctypes.CDLL(None, use_errno=True)
FILTER = ctypes.CDLL("libseccomp.so.2", use_errno=True)
FILTER.seccomp_init.restype = ctypes.c_void_p
FILTER.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
FILTER.seccomp_load.argtypes = [ctypes.c_void_p]


def drop(jail):
    uid = BUILD_UID if jail is None else RUN_UID
    require(LIBC.prctl(38, 1, 0, 0, 0) == 0, "no_new_privs failed")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    ctx = FILTER.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    require(ctx, "cannot initialize process filter")
    banned = "setsid setpgid ptrace process_vm_readv process_vm_writev socket socketpair mount unshare setns bpf"
    if jail is not None:
        banned += " fork vfork clone clone3 kill tkill tgkill"
    for name in banned.split():
        number = FILTER.seccomp_syscall_resolve_name(name.encode())
        require(
            number >= 0 and FILTER.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, number, 0) == 0,
            "cannot set process filter",
        )
    if jail is not None:
        os.chroot(jail)
        os.chdir("/")
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)
    require(
        FILTER.seccomp_load(ctx) == 0 and os.getuid() == os.geteuid() == uid, "cannot isolate child"
    )


def terminate_group(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait(timeout=5)
    # The verifier is a child subreaper. Detached process groups are blocked.
    until = time.monotonic() + 5
    while True:
        try:
            pid, _ = os.waitpid(-p.pid, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            require(time.monotonic() < until, "could not reap child group")
            time.sleep(0.005)


def execute(cmd, data, seconds, jail=None, tmp=None):
    """Bound both output streams and the wall time, even if stdin is ignored."""
    env = BUILD_ENV if tmp is None else dict(BUILD_ENV, TMPDIR=str(tmp))
    deadline = time.monotonic() + seconds
    p = subprocess.Popen(
        cmd,
        cwd="/",
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        start_new_session=True,
        preexec_fn=lambda: drop(jail),
    )
    stdout, stderr = bytearray(), bytearray()
    try:
        with selectors.DefaultSelector() as sel:
            for stream, buf in ((p.stdout, stdout), (p.stderr, stderr)):
                sel.register(stream, selectors.EVENT_READ, buf)
            if data:
                sel.register(p.stdin, selectors.EVENT_WRITE, None)
            else:
                p.stdin.close()
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SubmissionError("timeout")
                for key, _ in sel.select(remaining):
                    if key.fileobj == p.stdin:
                        try:
                            data = data[os.write(key.fd, data[:4096]) :]
                        except BrokenPipeError:
                            data = b""
                        if not data:
                            sel.unregister(p.stdin)
                            p.stdin.close()
                    else:
                        part = os.read(key.fd, 65536)
                        if not part:
                            sel.unregister(key.fileobj)
                            continue
                        key.data.extend(part)
                        if len(stdout) + len(stderr) > MAX_OUTPUT:
                            raise SubmissionError("output limit exceeded")
            try:
                rc = p.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                raise SubmissionError("timeout") from None
        return rc, bytes(stdout), bytes(stderr)
    finally:
        terminate_group(p)
        for stream in (p.stdin, p.stdout, p.stderr):
            stream.close()


def compile_model(work, jail, summary):
    src, units = stage(work)
    summary["translation_units"] = units
    rc, out, err = execute([str(src / "build.sh")], b"", BUILD_SECONDS, tmp=src / "build")
    if rc:
        message = (err or out).decode(errors="replace")[-8192:]
        raise SubmissionError(f"build exited {rc}\n{message}")
    exe = src / "build/device_vp"
    require(
        exe.exists()
        and stat.S_ISREG(exe.lstat().st_mode)
        and exe.stat().st_nlink == 1
        and os.access(exe, os.X_OK),
        "invalid build output",
    )
    target = jail / "model"
    shutil.copyfile(exe, target)
    # The unprivileged model can execute this file but cannot reopen it for reading.
    target.chmod(0o511)
    summary["handin_sha256"] = sha(target.read_bytes())


def check_case(case, jail, built):
    name, group, program, truth, expected = case
    result = dict(program=name, group=group, passed=False, reason=None)
    actual = None
    if built:
        try:
            rc, out, err = execute(["/model", "--program", "-"], program, RUN_SECONDS, jail=jail)
            if rc:
                result["reason"] = f"exit {rc}"
            else:
                actual = parse(out)
                result["passed"] = actual is not None and out == truth
                if not result["passed"]:
                    result["reason"] = "mismatch" if actual else "malformed output"
            if err:
                result["stderr"] = err[:512].decode(errors="replace")
        except SubmissionError as e:
            result["reason"] = str(e)
    else:
        result["reason"] = "build failed"
    want = expected[0]
    got = actual[0] if actual else {}
    keys = list(got)
    errors = []
    exact = near = 0
    first = None
    for pos, (key, (duration, function)) in enumerate(want.items()):
        # Re-align by stream-local key after a timing slip. Global order is
        # checked separately by the strict comparison of the entire result.
        observed = got.get(key)
        if observed:
            distance = abs(duration - observed[0])
            errors.append(distance)
            exact += int(distance == 0 and function == observed[1])
            near += int(distance <= 1 and function == observed[1])
        if first is None and (
            observed != (duration, function) or pos >= len(keys) or keys[pos] != key
        ):
            first = dict(
                program=name,
                stream=key[0],
                index=key[1],
                position=pos,
                expected=[duration, function],
                actual=observed,
                emitted_key=keys[pos] if pos < len(keys) else None,
            )
    if first is None and not result["passed"]:
        first = dict(program=name, reason="extra checkpoint or final record mismatch")
    result.update(
        intervals=len(want),
        exact=exact,
        within_one=near,
        first_wrong_interval=first,
        median_error=median(errors) if errors else None,
        missing=len(want.keys() - got.keys()),
        extra=len(got.keys() - want.keys()),
    )
    return result, errors


def metrics(rows):
    results = [row for row, _ in rows]
    errors = [err for _, values in rows for err in values]
    totals = {
        k: sum(r[k] for r in results)
        for k in ("passed", "intervals", "exact", "within_one", "missing", "extra")
    }
    return dict(
        programs=len(rows),
        **totals,
        pass_rate=totals["passed"] / len(rows),
        checkpoint_share=totals["exact"] / totals["intervals"],
        within_one_share=totals["within_one"] / totals["intervals"],
        median_error=median(errors) if errors else None,
        first_wrong_interval=next(
            (r["first_wrong_interval"] for r in results if not r["passed"]), None
        ),
    )


def reward(groups):
    paid_mean = sum(groups[g]["pass_rate"] for g in PAID) / len(PAID)
    return 0.8 * groups["long"]["pass_rate"] + 0.2 * paid_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-parts", action="store_true", help="write diagnostics only")
    args = parser.parse_args()
    require(os.geteuid() == 0, "root required")
    os.umask(0o077)
    private_dir(ROOT)
    prepare_logs()
    folder = ROOT / (
        "evidence_parts"
        if args.evidence_parts
        else "hidden"
        if (ROOT / "hidden").exists()
        else "hidden_seed_a"
    )
    cases, identity = load_cases(folder, args.evidence_parts)
    require(LIBC.prctl(36, 1, 0, 0, 0) == 0, "cannot enable child subreaper")
    summary = dict(
        handin_path=str(HANDIN),
        handin_built=False,
        handin_ran=False,
        build_error=None,
        simulator_sha256=identity,
        manifest_sha256=sha((folder / "programs.json").read_bytes()),
        isolation=dict(
            compiler_uid=BUILD_UID,
            runtime_uid=RUN_UID,
            stdin=True,
            chroot=True,
            no_new_privs=True,
            seccomp=True,
            groups_reaped=False,
        ),
    )
    with tempfile.TemporaryDirectory(prefix="verify-", dir="/tmp") as tmp:
        work = Path(tmp)
        work.chmod(0o711)
        jail = runtime(work)
        try:
            compile_model(work, jail, summary)
            summary["handin_built"] = True
        except SubmissionError as e:
            summary["build_error"] = str(e)
        rows = [check_case(case, jail, summary["handin_built"]) for case in cases]
    summary["handin_ran"] = summary["handin_built"] and bool(rows)
    summary["isolation"]["groups_reaped"] = True
    groups = {
        g: metrics([x for x in rows if x[0]["group"] == g])
        for g in dict.fromkeys(c[1] for c in cases)
    }
    overall = metrics(rows)
    summary.update(
        groups=groups,
        overall=overall,
        checkpoint_share=overall["checkpoint_share"],
        programs=[r for r, _ in rows],
        diagnostic=args.evidence_parts,
    )
    if not args.evidence_parts:
        summary.update(
            reward=reward(groups),
            long_pass=groups["long"]["passed"],
            long_total=groups["long"]["programs"],
        )
    publish("summary.json", summary, 0o600)
    if not args.evidence_parts:
        publish("reward.json", {"reward": summary["reward"]}, 0o644)


if __name__ == "__main__":
    main()
