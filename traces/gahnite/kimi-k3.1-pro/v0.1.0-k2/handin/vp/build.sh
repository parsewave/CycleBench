#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
prefix=${SYSTEMC_HOME:-/opt/systemc}
out="$root/build"
mkdir -p "$out"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -iquote "$root" -isystem "$prefix/include" -idirafter "$root")
test -f "$root/device_vp.cpp" && test -f "$root/device_vp.h" || exit 1
# Inline kernel access can disappear from the optimized object. Inspect only
# hand-in files, before expansion of any SystemC or TLM library headers.
mapfile -d '' -t sources < <(find "$root" \( -path "$root/harness" -o -path "$out" \) -prune -o \
    -type f \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' \) -print0 | sort -z)
python3 - "$root" "${flags[@]}" "${sources[@]}" <<'PY'
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

root = Path(sys.argv[1])
dependencies = None
ignored = re.compile(r'''//[^\n]*|/\*.*?\*/|
    (?:u8|u|U|L)?R"([^\s()\\]{0,16})\(.*?\)\1"|
    "(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|
    \b[0-9][a-zA-Z0-9_']*''', re.S | re.X)
reserved = re.compile(
    r'\b(?:main|sc_main|sc_elab_and_sim|sc_start|sc_stop|sc_pause|sc_simcontext|'
    r'sc_get_curr_simcontext|sc_curr_simcontext|dlsym|dlvsym)\b|\bsimcontext\s*\(')
for base, dirs, names in os.walk(root):
    if Path(base) == root:
        dirs[:] = [d for d in dirs if d not in ('harness', 'build')]
    for name in names:
        path = Path(base) / name
        # Extensionless headers can be part of the model. Unrelated files
        # such as Makefiles and local executables are not C++ source.
        if not path.suffix:
            if dependencies is None:
                deps = subprocess.check_output(['g++', '-M', '-MT', 'unit', *sys.argv[2:]],
                                               text=True)
                dependencies = {Path(p).resolve() for p in shlex.split(deps)}
            if path.resolve() not in dependencies:
                continue
        if path.suffix.lower() not in ('', '.h', '.hh', '.hpp', '.hxx', '.inc', '.ipp',
                                       '.inl', '.tpp', '.tcc', '.c', '.cpp', '.cc', '.cxx'):
            continue
        source = path.read_text(errors='replace').replace('\\\n', '')
        tokens = ignored.sub(' ', source)
        hit = reserved.search(re.sub(r'\s*##\s*', '', tokens))
        if hit:
            sys.exit(f"Reserved entry point or kernel access in {path} ({hit[0]})")
PY
objects=()
for src in "${sources[@]}"; do
    obj="$out/model-${#objects[@]}.o"
    g++ "${flags[@]}" -c "$src" -o "$obj"
    nm -C "$obj" > "$out/symbols"
    if grep -Eq ' (main|sc_main|sc_elab_and_sim|dlsym|dlvsym|sc_core::sc_(elab_and_sim|start|stop|pause|get_curr_simcontext)|sc_core::sc_simcontext::(simulate|elaborate|prepare_to_simulate))(\(|$)| [^U] sc_core::sc_curr_simcontext$' "$out/symbols"; then
        echo "Reserved entry point or kernel call in $src" >&2
        exit 1
    fi
    objects+=("$obj")
done
g++ "${flags[@]}" -c "$root/harness/main.cpp" -o "$out/harness.o"
nm "$out/harness.o" > "$out/entry"
grep -Eq ' T main$' "$out/entry"
grep -Eq ' T sc_main$' "$out/entry"
grep -Eq ' U sc_elab_and_sim$' "$out/entry"
g++ "$out/harness.o" "${objects[@]}" -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -lsystemc -pthread -o "$out/device_vp"
