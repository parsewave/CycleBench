#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?source root}
OUT=${2:?output executable}
: "${SYSTEMC_HOME:=/opt/systemc}"
CXX=${CXX:-c++}
mapfile -t SOURCES < <(find "$ROOT" -type f \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' \) ! -path "$ROOT/harness/*" -print | sort)
if [[ ${#SOURCES[@]} -eq 0 ]]; then echo 'no hand-in sources' >&2; exit 2; fi
mkdir -p "$(dirname "$OUT")"
cmd=("$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror
  -DSC_DISABLE_COPYRIGHT_MESSAGE "-I$SYSTEMC_HOME/include" "-I$ROOT" "-I$ROOT/harness")
cmd+=("${SOURCES[@]}" "$ROOT/harness/main.cpp")
if [[ -f "$SYSTEMC_HOME/lib/libsystemc.a" ]]; then
  cmd+=("$SYSTEMC_HOME/lib/libsystemc.a")
else
  cmd+=("-L$SYSTEMC_HOME/lib" "-Wl,-rpath,$SYSTEMC_HOME/lib" -lsystemc)
fi
cmd+=(-pthread -o "$OUT")
exec "${cmd[@]}"
