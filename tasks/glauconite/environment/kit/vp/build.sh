#!/bin/bash
set -euo pipefail
export LC_ALL=C
root=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$root"
prefix=${SYSTEMC_HOME:-/opt/systemc}
python3 - "$prefix" <<'PY'
from pathlib import Path
import re
import subprocess
import sys
import tempfile

prefix = Path(sys.argv[1]).resolve()
sources = []
ext = {'.cpp', '.cc', '.cxx'}
skip = {'harness', 'build'}
# Check user code before optimization, including inline and unused definitions.
literals = re.compile(r'''//[^\n]*|/\*.*?\*/|R"([^\s()\\]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''', re.S | re.X)
reserved = re.compile(r'\b(?:main|sc_main|sc_start|sc_stop|sc_pause|sc_elab_and_sim|sc_get_curr_simcontext|sc_simcontext|sc_initialize|prepare_to_simulate|elaborate|dlsym|dlopen)\b')
for p in sorted(Path('.').rglob('*')):
    if p.parts[0] in skip:
        continue
    if p.is_symlink():
        sys.exit(f'unsupported link: {p}')
    if not p.is_file() or p.suffix not in ext | {'.h', '.hpp', '.hxx', '.hh', '.inc', '.ipp', '.tpp'}:
        continue
    code = literals.sub(' ', p.read_text().replace('\\\n',''))
    if reserved.search(code):
        sys.exit(f'reserved entry or kernel API in {p}')
    if p.suffix in ext:
        sources.append(p)

flags = ['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-pthread',
         '-isystem',str(prefix/'include'),'-I.']
lib = str(prefix/'lib')
def compile_one(src, obj):
    subprocess.run(flags + ['-c', str(src.resolve()), '-o', str(obj)], check=True)
    return subprocess.check_output(['nm','-C',str(obj)], text=True)

with tempfile.TemporaryDirectory() as tmp:
    objects = []
    for i, src in enumerate(sources):
        obj = Path(tmp)/f'user{i}.o'
        syms = compile_one(src, obj)
        if re.search(r'\b(?:main|sc_main|sc_elab_and_sim|sc_start|sc_stop|sc_pause|sc_initialize|dlsym|dlopen)\b|sc_simcontext::(?:simulate|elaborate|prepare_to_simulate)\b', syms):
            sys.exit(f'forbidden symbol in {src}')
        objects.append(str(obj))
    harness = Path(tmp)/'driver.o'
    symbols = compile_one(Path('harness/main.cpp'), harness)
    for symbol in ('main', 'sc_main'):
        if len(re.findall(rf' T {symbol}$', symbols, re.M)) != 1:
            sys.exit('incorrect entry ownership')
    subprocess.run(['g++',str(harness),*objects,'-L'+lib,'-Wl,-rpath,'+lib,
                    '-lsystemc','-pthread','-o','device_vp'], check=True)
PY
