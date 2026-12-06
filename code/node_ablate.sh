#!/bin/bash
# Compute node. usage: node_ablate.sh JOBS_JSON OUT_DIR NAMES_FILE   (one ablate.py job per name; finished names are skipped)
# PP_PAR = jobs in parallel (default 16), HE_THREADS = threads per job (default 8).
source "$(dirname "$(readlink -f "$0")")/../config.sh"
JOBS=$(readlink -f "$1"); mkdir -p "$2"; OUT=$(readlink -f "$2"); T=${HE_THREADS:-8}; PAR=${PP_PAR:-16}; i=0
for name in $(cat "$3"); do
  [ -f "$OUT/${name}_top5.npz" ] && continue
  ( export APPTAINERENV_AR=$AR APPTAINERENV_AR_THREADS=$T APPTAINERENV_OMP_NUM_THREADS=$T APPTAINERENV_OPENBLAS_NUM_THREADS=$T
    export APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]}
    $AR_APPTAINER exec --nv --cleanenv -B "$AR" --pwd "$AR/code" "$AR_SIF" python "$AR/code/ablate.py" "$JOBS" "$name" "$OUT" > "$OUT/$name.log" 2>&1
    echo "$name exit $?" >> "$OUT/_status" ) &
  i=$((i+1)); [ "$(jobs -rp | wc -l)" -ge "$PAR" ] && wait -n
done
wait; echo "ABLATE_DONE $(hostname -s)" >> "$OUT/_status"
