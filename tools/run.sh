#!/usr/bin/env bash
# Run one CycleBench task with Harbor.
#   tools/run.sh <task> oracle                 reference model, expected score 1.0
#   tools/run.sh <task> nop                    empty hand-in, expected score 0.0
#   tools/run.sh <task> <agent> <model> [...]  an agent, e.g. claude-code anthropic/claude-fable-5-2
# Extra arguments are passed to `harbor run`. Results go to runs/<task>-<agent>-<time>/.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
task="${1:?task name, one of: $(ls "$here/tasks" | tr '\n' ' ')}"
agent="${2:?agent: oracle, nop, or a Harbor agent name}"
shift 2
[ -d "$here/tasks/$task" ] || { echo "no such task: $task" >&2; exit 2; }
command -v harbor >/dev/null || { echo "harbor not found: uv tool install harbor==0.30.0" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "docker is not running" >&2; exit 2; }
model=()
if [ "$agent" != oracle ] && [ "$agent" != nop ]; then
  model=(-m "${1:?model id for agent $agent}"); shift
fi
out="$here/runs/$task-$agent-$(date -u +%Y%m%dT%H%M%SZ)"
harbor run -p "$here/tasks/$task" -a "$agent" "${model[@]}" -y -o "$out" "$@"
"$here/tools/score.py" "$out"
