#!/bin/bash
# Compute node. usage: node_hidden_eval.sh OUT_DIR name=router.py[:ENV=V,ENV2=V] ...
# Scores each router on the hidden splits, in parallel. The router's directory is copied first, so the scored code is frozen.
source "$(dirname "$(readlink -f "$0")")/../config.sh"
mkdir -p "$1"; OUT=$(readlink -f "$1"); shift
T=${HE_THREADS:-16}; i=0
for spec in "$@"; do
  name=${spec%%=*}; rest=${spec#*=}; path=$(readlink -f "${rest%%:*}"); envs=""; [[ $rest == *:* ]] && envs=${rest#*:}
  mkdir -p "$OUT/code_$name"; cp -r "$(dirname "$path")"/. "$OUT/code_$name/" 2>/dev/null
  rp=$OUT/code_$name/$(basename "$path")
  ( export APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]} APPTAINERENV_AR=$AR \
           APPTAINERENV_AR_THREADS=$T APPTAINERENV_OMP_NUM_THREADS=$T APPTAINERENV_OPENBLAS_NUM_THREADS=$T
    for kv in ${envs//,/ }; do export APPTAINERENV_$kv; done
    $AR_APPTAINER exec --nv --cleanenv -B "$AR" --pwd "$OUT/code_$name" "$AR_SIF" python "$AR/code/hidden_eval.py" "$rp" "$OUT/$name" > "$OUT/$name.log" 2>&1
    echo "$name exit $?" >> "$OUT/_status" ) &
  i=$((i+1))
done
wait; echo HIDDEN_DONE >> "$OUT/_status"
