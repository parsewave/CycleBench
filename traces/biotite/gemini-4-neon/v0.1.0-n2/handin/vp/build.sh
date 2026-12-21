#!/usr/bin/env bash
set -euo pipefail
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT=${1:-"$ROOT/build"}
mkdir -p "$OUT"
: "${SYSTEMC_HOME:=/opt/systemc}"
CXX=${CXX:-c++}
exec "$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  -DSC_DISABLE_COPYRIGHT_MESSAGE \
  -I"$SYSTEMC_HOME/include" -I"$ROOT" -I"$ROOT/harness" \
  "$ROOT/device_vp.cpp" "$ROOT/harness/main.cpp" \
  -L"$SYSTEMC_HOME/lib" -Wl,-rpath,"$SYSTEMC_HOME/lib" \
  -lsystemc -pthread -o "$OUT/device_vp"
