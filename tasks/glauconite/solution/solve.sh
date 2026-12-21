#!/bin/bash
set -euo pipefail
src="$(dirname "$(realpath "$0")")"
cp "$src"/*.h "$src/device_vp.cpp" /app/vp/
