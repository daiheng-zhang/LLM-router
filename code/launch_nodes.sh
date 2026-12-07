#!/bin/bash
# Login node. usage: launch_nodes.sh RUN_NAME MINUTES NODE [NODE ...]
# One agent per compute node (all of the node's GPUs and cores), so agents cannot disturb each other.
# AGENT_* variables (see harness/run_agent.sh) are passed through.
source "$(dirname "$(readlink -f "$0")")/../config.sh"
RUNS=$AR/runs/$1; MIN=$2; shift 2; mkdir -p "$RUNS"; i=0
ENVS=""; for v in AGENT_BASE AGENT_PROMPT AGENT_CONTINUE AGENT_THREADS AGENT_MODEL AGENT_EFFORT; do [ -n "${!v:-}" ] && ENVS="$ENVS $v=${!v}"; done
for n in "$@"; do
  ssh -n -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$n" "env $ENVS setsid nohup bash $AR/harness/run_agent.sh $RUNS/agent$i all $MIN > $RUNS/launcher_$i.log 2>&1 < /dev/null &"
  echo "agent$i -> $n" | tee -a "$RUNS/nodes.txt"; i=$((i+1))
done
