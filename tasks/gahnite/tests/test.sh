#!/bin/bash
set -euo pipefail
# Grade the whole /app/vp hand-in. Only score.py publishes /logs/verifier/reward.json.
exec /usr/bin/python3 -I -B /tests/score.py
