#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
HANDIN=${HANDIN:-/app/vp}
OUT=${OUT:-/logs/verifier}
mkdir -p "$OUT"
exec env PYTHONDONTWRITEBYTECODE=1 python3 "$ROOT/score.py" --handin "$HANDIN" --out "$OUT" \
  --set "$ROOT/hidden_seed_a" --set "$ROOT/hidden_seed_b" \
  --diagnostic-set "$ROOT/evidence_parts" \
  --simulator "${BIOTITE_SIMULATOR:-$ROOT/simulator/bio_dev}"
