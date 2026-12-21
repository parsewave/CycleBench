#!/bin/bash
set -euo pipefail
umask 077
# The supervisor stages /app/vp and publishes both files after reaping all children.
/usr/bin/python3 -I -B /tests/score.py
test -s /logs/verifier/summary.json
test -s /logs/verifier/reward.json
