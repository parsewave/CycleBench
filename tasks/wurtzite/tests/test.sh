#!/bin/bash
set -euo pipefail
exec /usr/bin/python3 -I -B /tests/score.py --handin /app/vp --reward /logs/verifier/reward.json
