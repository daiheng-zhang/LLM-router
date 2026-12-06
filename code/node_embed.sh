#!/bin/bash
# Compute node: embed all queries, then export the agent-visible data. Weights are copied to /tmp first
# (loading them straight from the shared file system stalled).
source "$(dirname "$(readlink -f "$0")")/../config.sh"
LOCAL=/tmp/$USER-ar-models/$(basename "$AR_EMB_MODEL")
[ -d "$LOCAL" ] || { mkdir -p "$(dirname "$LOCAL")" && cp -r "$AR_EMB_MODEL" "$LOCAL"; }
export APPTAINERENV_AR=$AR APPTAINERENV_EMB_MODEL=$LOCAL APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[0]}
$AR_APPTAINER exec --nv --cleanenv -B "$AR" "$AR_SIF" bash -c 'cd $AR && python code/embed.py && python code/export_agent_data.py' && echo EMBED_DONE
