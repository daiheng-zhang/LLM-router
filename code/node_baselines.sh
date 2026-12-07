#!/bin/bash
# Compute node: baseline sweep (run_baselines.sh inside the container). usage: node_baselines.sh
source "$(dirname "$(readlink -f "$0")")/../config.sh"
export APPTAINERENV_AR=$AR APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[-1]}
$AR_APPTAINER exec --nv --cleanenv -B "$AR" "$AR_SIF" bash "$AR/code/${1:-run_baselines.sh}"
echo BASELINES_DONE
