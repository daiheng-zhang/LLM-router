#!/bin/bash
# Compute node. usage: run_agent.sh RUN_DIR GPU_UUID|all MINUTES
# One Claude Code agent in a sandbox that sees only its workspace (no hidden data, no other agents).
# Optional env: AGENT_BASE (dir under the repo, default agent_base), AGENT_PROMPT (file in harness/, default prompt.md),
# AGENT_CONTINUE (file in harness/ with the re-prompt text), AGENT_THREADS (default 32), AGENT_MODEL, AGENT_EFFORT.
set -u
source "$(dirname "$(readlink -f "$0")")/../config.sh"
RUN=$1; GPU=$2; MIN=$3; TH=${AGENT_THREADS:-32}
[ "$GPU" = all ] && GPU=$(IFS=,; echo "${AR_GPUS[*]}")
mkdir -p "$RUN/work/submission" "$RUN/home" "$RUN/harness" "$RUN/logs"
cp -rL "$AR/${AGENT_BASE:-agent_base}/." "$RUN/work/"; rm -rf "$RUN/work/__pycache__" "$RUN/work"/*/__pycache__
chmod -R a-w "$RUN/work/data"; [ -d "$RUN/work/refs" ] && chmod -R a-w "$RUN/work/refs"
cp "$AR/harness/timer.sh" "$RUN/work/timer.sh"
cp "$AR/harness/solve.sh" "$RUN/harness/"; cp "$AR/harness/${AGENT_PROMPT:-prompt.md}" "$RUN/harness/prompt.md"
[ -n "${AGENT_CONTINUE:-}" ] && cp "$AR/harness/$AGENT_CONTINUE" "$RUN/harness/continue.md"
echo $(( $(date +%s) + MIN*60 )) > "$RUN/harness/deadline"
export APPTAINERENV_CLAUDE_CODE_OAUTH_TOKEN="$(cat "$AR_OAUTH_TOKEN_FILE")"
export APPTAINERENV_CUDA_VISIBLE_DEVICES=$GPU APPTAINERENV_AR_THREADS=$TH APPTAINERENV_OMP_NUM_THREADS=$TH \
       APPTAINERENV_MKL_NUM_THREADS=$TH APPTAINERENV_OPENBLAS_NUM_THREADS=$TH \
       APPTAINERENV_AGENT_MODEL=${AGENT_MODEL:-claude-opus-5-5} APPTAINERENV_AGENT_EFFORT=${AGENT_EFFORT:-high}
date +%s > "$RUN/logs/start"
timeout --signal=TERM --kill-after=60 $((MIN+1))m \
  "$AR_APPTAINER" exec --nv --containall --cleanenv --home "$RUN/home:/home/agent" \
    -B "$RUN/work:/work" -B "$RUN/harness:/harness:ro" -B "$AR_CLAUDE_BIN:/opt/claude/claude:ro" \
    --pwd /work "$AR_SIF" bash /harness/solve.sh > "$RUN/logs/events.jsonl" 2> "$RUN/logs/stderr.log"
echo "exit $?" > "$RUN/logs/exit"
date +%s > "$RUN/logs/end"
