#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SYSTEMC_HOME="${SYSTEMC_HOME:-/opt/systemc}"
python3 - <<'PY'
from pathlib import Path
import os, re, subprocess, tempfile

home = Path(os.environ["SYSTEMC_HOME"])
flags = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
         "-isystem", str(home/"include"), "-I."]
files = sorted(p for p in Path(".").rglob("*")
               if p.parts[0] not in ("harness", "build") and p.is_file())
units = [p for p in files if p.suffix in (".cc",".cpp",".cxx")]
if Path("device_vp.cpp") not in units or Path("device_vp.h") not in files:
    raise SystemExit("Missing device_vp.cpp or device_vp.h")
tokens = re.compile(r'''//[^\n]*|/\*.*?\*/|R"([^ ()\\\t\n]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''', re.S|re.X)
reserved = re.compile(r'\b(?:main|sc_main|sc_elab_and_sim|sc_start|sc_stop|sc_pause|sc_initialize|sc_cycle|sc_get_curr_simcontext|sc_simcontext|prepare_to_simulate|elaborate|dlsym|dlopen)\b')
for p in files:
    if p not in units and p.suffix not in (".h",".hh",".hpp",".hxx",".inc",".ipp",".tpp",".inl"):
        continue
    code = tokens.sub(" ", p.read_text().replace("\\\n",""))
    hit = reserved.search(code)
    if hit:
        raise SystemExit(f"{p}: reserved entry point or kernel access {hit.group()}")
with tempfile.TemporaryDirectory() as tmp:
    objs = []
    for src in [*units,Path("harness/main.cpp")]:
        obj = Path(tmp)/f"{len(objs)}.o"
        subprocess.run([*flags,"-c",src,"-o",obj],check=True)
        syms = subprocess.check_output(["nm","-C",obj],text=True)
        defined = set(re.findall(r"^\w+\s+\w\s+(main|sc_main)$",syms,re.M))
        if src in units:
            if defined or re.search(r'\b(?:sc_elab_and_sim|sc_main|dlsym|dlopen)\b|sc_core::(?:sc_start|sc_stop|sc_pause|sc_initialize|sc_cycle|sc_simcontext::(?:simulate|elaborate|prepare_to_simulate))\(',syms):
                raise SystemExit(f"{src}: forbidden kernel or entry symbol")
        elif defined != {"main","sc_main"}:
            raise SystemExit("Both entry points must belong to the harness")
        objs.append(obj)
    lib = home/"lib"
    subprocess.run([*flags,*objs,"-L"+str(lib),"-Wl,-rpath,"+str(lib),"-lsystemc","-o","device_vp"],check=True)
PY
