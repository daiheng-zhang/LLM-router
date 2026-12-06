#!/bin/bash
# Compute node. usage: launch_agents.sh RUN_NAME MINUTES [N_AGENTS]   (one GPU per agent)
source "$(dirname "$(readlink -f "$0")")/../config.sh"
RUNS=$AR/runs/$1; MIN=$2; N=${3:-${#AR_GPUS[@]}}
mkdir -p "$RUNS"
for i in $(seq 0 $((N-1))); do
  bash "$AR/harness/run_agent.sh" "$RUNS/agent$i" "${AR_GPUS[$((i % ${#AR_GPUS[@]}))]}" "$MIN" > "$RUNS/launcher_$i.log" 2>&1 &
  sleep 5
done
wait
echo ALL_AGENTS_DONE > "$RUNS/_DONE"
