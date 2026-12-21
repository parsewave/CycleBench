#!/bin/bash
set -euo pipefail
export SYSTEMC_HOME="${SYSTEMC_HOME:-/opt/systemc}"
python3 - "$(dirname "$(realpath "$0")")" <<'PY'
import os, re, subprocess, sys, tempfile
from pathlib import Path

root = Path(sys.argv[1])
home = Path(os.environ["SYSTEMC_HOME"])
sources = []
literal = re.compile(r'''//[^\n]*|/\*.*?\*/|R"([^()\s\\]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|(?<![0-9A-Za-z_])(?:u8|u|U|L)?'(?:\\.|[^'\\])*' ''', re.S | re.X)
reserved = r'(?:main|sc_main|sc_elab_and_sim|sc_start|sc_stop|sc_pause|sc_get_curr_simcontext|sc_curr_simcontext|sc_simcontext|prepare_to_simulate|elaborate|dlsym|dlopen)'

def check_source(path, text):
    code = literal.sub(' ', text.replace('\\\n',''))
    if re.search(r'\b'+reserved+r'\b', code):
        sys.exit(f'{path.name} uses a reserved entry point or kernel interface')

def check_expansion(path):
    # The preprocessor marks system headers and their macro expansions with 3.
    # Inspect user tokens after concatenation, including calls optimized away.
    expanded = subprocess.check_output([*compiler, '-E', path], text=True)
    user = True
    lines = []
    for line in expanded.splitlines():
        if line.startswith('# '):
            user = '3' not in line.rsplit('"',1)[-1].split()
        elif user:
            lines.append(line)
    check_source(path, '\n'.join(lines))

for p in sorted(root.rglob('*')):
    if p.relative_to(root).parts[0] in ('harness', 'build') or not p.is_file():
        continue
    if p.name.lower().startswith('libsystemc'):
        sys.exit('use the installed SystemC library')
    if p.suffix not in ('.h','.hh','.hpp','.hxx','.inc','.ipp','.tpp','.cc','.cpp','.cxx'):
        continue
    check_source(p, p.read_text())
    if p.suffix in ('.cc','.cpp','.cxx'):
        sources.append(p)
if root/'device_vp.cpp' not in sources or not (root/'device_vp.h').is_file():
    sys.exit('missing device_vp.cpp or device_vp.h')

def run(*args):
    subprocess.run(args, check=True)

compiler = ['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-pthread','-isystem',home/'include','-iquote',root]
for p in sources:
    check_expansion(p)
with tempfile.TemporaryDirectory() as tmp:
    objects = []
    for i, p in enumerate([root/'harness/main.cpp', *sources]):
        obj = Path(tmp)/f'{i}.o'
        run(*compiler,'-c',p,'-o',obj)
        symbols = subprocess.check_output(['nm','-C',obj],text=True)
        defined = subprocess.check_output(['nm','-C','--defined-only',obj],text=True)
        entry = re.findall(r'^[0-9a-fA-F]+ [A-Za-z] (main|sc_main)$', defined, re.M)
        if sorted(entry) != ([] if i else ['main','sc_main']):
            sys.exit('invalid entry point ownership')
        if re.search(r'\bsc_elab_and_sim\b', defined) or (i and re.search(
            r'\b(?:sc_elab_and_sim|sc_start|sc_stop|sc_pause|dlsym|dlopen)\b|sc_simcontext::(?:elaborate|simulate|prepare_to_simulate)\(', symbols)):
            sys.exit('forbidden kernel access')
        objects.append(obj)
    run('g++','-pthread',*objects,'-L'+str(home/'lib'),'-Wl,-rpath,'+str(home/'lib'),
        '-lsystemc','-o',root/'device_vp')
PY
