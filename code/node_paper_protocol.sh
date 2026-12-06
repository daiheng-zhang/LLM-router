#!/bin/bash
# Compute node. usage: node_paper_protocol.sh OUT_DIR name=router.py[:ENV=V,ENV2=V] ...
# Scores each router under the paper's 5-seed 70/30 protocol (paper_protocol.py; run paper_splits.py first).
# PP_PAR = routers in parallel (default 4), HE_THREADS = threads per router, PP_CPU=1 = CPU only (no GPU is touched).
source "$(dirname "$(readlink -f "$0")")/../config.sh"
mkdir -p "$1"; OUT=$(readlink -f "$1"); shift
T=${HE_THREADS:-16}; PAR=${PP_PAR:-4}; NV=--nv; [ "${PP_CPU:-0}" = 1 ] && NV=; i=0
for spec in "$@"; do
  name=${spec%%=*}; rest=${spec#*=}; path=$(readlink -f "${rest%%:*}"); envs=""; [[ $rest == *:* ]] && envs=${rest#*:}
  mkdir -p "$OUT/code_$name"; cp -r "$(dirname "$path")"/. "$OUT/code_$name/" 2>/dev/null
  rp=$OUT/code_$name/$(basename "$path")
  ( export APPTAINERENV_AR=$AR APPTAINERENV_AR_THREADS=$T APPTAINERENV_OMP_NUM_THREADS=$T APPTAINERENV_OPENBLAS_NUM_THREADS=$T
    export APPTAINERENV_CUDA_VISIBLE_DEVICES=; [ -n "$NV" ] && export APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]}
    for kv in ${envs//,/ }; do export APPTAINERENV_$kv; done
    nice -n 15 $AR_APPTAINER exec $NV --cleanenv -B "$AR" --pwd "$OUT/code_$name" "$AR_SIF" python "$AR/code/paper_protocol.py" "$rp" "$OUT/$name" > "$OUT/$name.log" 2>&1
    echo "$name exit $?" >> "$OUT/_status" ) &
  i=$((i+1)); [ "$(jobs -rp | wc -l)" -ge "$PAR" ] && wait -n
done
wait; echo PAPER_DONE >> "$OUT/_status"
