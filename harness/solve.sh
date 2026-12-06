#!/bin/bash
# Runs inside the container. stdout = stream-json events.
cd /work
export PATH=/opt/claude:$PATH
export DISABLE_AUTOUPDATER=1 DISABLE_TELEMETRY=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 BASH_MAX_TIMEOUT_MS=3600000
M=${AGENT_MODEL:-claude-opus-5-5}; E=${AGENT_EFFORT:-high}
FLAGS="--print --verbose --output-format stream-json --thinking-display summarized --model $M --effort $E --dangerously-skip-permissions --strict-mcp-config"
claude $FLAGS < /harness/prompt.md
while true; do
  R=$(( $(cat /harness/deadline) - $(date +%s) ))
  [ $R -lt 360 ] && break
  echo "{\"type\":\"harness\",\"event\":\"reprompt\",\"remaining_s\":$R}"
  printf 'You still have %d minutes left. You are running non-interactively: nothing will wake you up, so poll background jobs yourself instead of ending your turn. Keep improving the router (or strengthen the evidence for it with ablations), and keep submission/router.py and submission/NOTES.md up to date.' $((R/60)) \
    | claude $FLAGS --continue
done
echo '{"type":"harness","event":"done"}'
