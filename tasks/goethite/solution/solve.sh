#!/bin/bash
set -euo pipefail
src="$(dirname "$0")"
cp "$src"/*.h "$src/device_vp.cpp" /app/vp/
