#!/bin/bash
# Runs inside the container. stdout = stream-json events.
cd /work
export PATH=/opt/claude:$PATH
export DISABLE_AUTOUPDATER=1 DISABLE_TELEMETRY=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 BASH_MAX_TIMEOUT_MS=3600000
M=${AGENT_MODEL:-claude-opus-5-5}; E=${AGENT_EFFORT:-high}
FLAGS="--print --verbose --output-format stream-json --thinking-display summarized --model $M --effort $E --dangerously-skip-permissions --strict-mcp-config"
claude $FLAGS < /harness/prompt.md
# Re-prompt while time remains. A continuation turn shorter than 45 s means the agent had nothing left to do;
# after 3 such turns in a row, stop instead of spinning (one agent once ended 140 near-empty turns).
CONT='You still have %d minutes left. You are running non-interactively: nothing will wake you up, so poll background jobs yourself instead of ending your turn. Keep improving the router (or strengthen the evidence for it with ablations), and keep submission/router.py and submission/NOTES.md up to date.'
[ -f /harness/continue.md ] && CONT=$(cat /harness/continue.md)   # must contain exactly one %d (minutes left) and no other %
IDLE=0
while true; do
  R=$(( $(cat /harness/deadline) - $(date +%s) ))
  [ $R -lt 360 ] && break
  if [ $IDLE -ge 3 ]; then echo "{\"type\":\"harness\",\"event\":\"stop_idle\",\"remaining_s\":$R}"; break; fi
  echo "{\"type\":\"harness\",\"event\":\"reprompt\",\"remaining_s\":$R}"
  T0=$(date +%s)
  printf "$CONT" $((R/60)) \
    | claude $FLAGS --continue
  if [ $(( $(date +%s) - T0 )) -lt 45 ]; then IDLE=$((IDLE+1)); else IDLE=0; fi
done
echo '{"type":"harness","event":"done"}'
