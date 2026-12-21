#!/bin/bash
set -euo pipefail
umask 077
exec /usr/bin/python3 -I -B /tests/score.py --vp /app/vp --reward /logs/verifier/reward.json
