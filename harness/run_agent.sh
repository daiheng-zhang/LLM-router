#!/bin/bash
# Compute node. usage: run_agent.sh RUN_DIR GPU_UUID MINUTES
# One Claude Code agent in a sandbox that sees only its workspace (no hidden data, no other agents).
set -u
source "$(dirname "$(readlink -f "$0")")/../config.sh"
RUN=$1; GPU=$2; MIN=$3
mkdir -p "$RUN/work/submission" "$RUN/home" "$RUN/harness" "$RUN/logs"
cp -r "$AR/agent_base/." "$RUN/work/"; chmod -R a-w "$RUN/work/data"
cp "$AR/harness/timer.sh" "$RUN/work/timer.sh"
cp "$AR/harness/solve.sh" "$AR/harness/prompt.md" "$RUN/harness/"
echo $(( $(date +%s) + MIN*60 )) > "$RUN/harness/deadline"
export APPTAINERENV_CLAUDE_CODE_OAUTH_TOKEN="$(cat "$AR_OAUTH_TOKEN_FILE")"
export APPTAINERENV_CUDA_VISIBLE_DEVICES=$GPU APPTAINERENV_AR_THREADS=32 APPTAINERENV_OMP_NUM_THREADS=32 \
       APPTAINERENV_MKL_NUM_THREADS=32 APPTAINERENV_OPENBLAS_NUM_THREADS=32 \
       APPTAINERENV_AGENT_MODEL=${AGENT_MODEL:-claude-opus-5-5} APPTAINERENV_AGENT_EFFORT=${AGENT_EFFORT:-high}
date +%s > "$RUN/logs/start"
timeout --signal=TERM --kill-after=60 $((MIN+1))m \
  "$AR_APPTAINER" exec --nv --containall --cleanenv --home "$RUN/home:/home/agent" \
    -B "$RUN/work:/work" -B "$RUN/harness:/harness:ro" -B "$AR_CLAUDE_BIN:/opt/claude/claude:ro" \
    --pwd /work "$AR_SIF" bash /harness/solve.sh > "$RUN/logs/events.jsonl" 2> "$RUN/logs/stderr.log"
echo "exit $?" > "$RUN/logs/exit"
date +%s > "$RUN/logs/end"
