#!/bin/bash
# Compute node: CV sweep of the baseline routers (results in runs/baseline_ws/eval_log.jsonl).
source "$(dirname "$(readlink -f "$0")")/../config.sh"
export APPTAINERENV_AR=$AR APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[-1]}
$AR_APPTAINER exec --nv --cleanenv -B "$AR" "$AR_SIF" bash "$AR/code/run_baselines.sh"
echo BASELINES_DONE
