#!/bin/bash
# Compute node. The comparison inside LLMRouterBench's own pipeline (see lrb_pipeline.py).
# usage: node_lrb.sh OUT_DIR JOBS_FILE [EMB_TAG ...]     JOBS_FILE (lrb_jobs.py) lines: POOL METHOD[:router.py] SEEDS(comma) [LRB_ENV]
# Step 1 is their README command, unchanged, for every (pool, seed); step 2 runs every job under every embedding tag
# (default gte_prompt), PP_PAR in parallel with HE_THREADS threads each. Finished (tag, pool, seed, method) are skipped.
source "$(dirname "$(readlink -f "$0")")/../config.sh"
mkdir -p "$1"; OUT=$(readlink -f "$1"); JOBS=$(readlink -f "$2"); shift 2; T=${HE_THREADS:-8}; PAR=${PP_PAR:-16}
[ -e "$AR_LRB/results/bench" ] || ln -s "$AR/raw/bench-release" "$AR_LRB/results/bench"     # where their configs expect the data
export APPTAINERENV_AR=$AR APPTAINERENV_AR_LRB=$AR_LRB APPTAINERENV_AR_THREADS=$T APPTAINERENV_OMP_NUM_THREADS=$T APPTAINERENV_OPENBLAS_NUM_THREADS=$T
export APPTAINERENV_TIKTOKEN_CACHE_DIR=$AR/hidden/tiktoken
run() { $AR_APPTAINER exec --nv --cleanenv -B "$AR" --pwd "$AR_LRB" "$AR_SIF" "$@" < /dev/null; }
cfg() { [ "$1" = small ] && echo config/baseline_config.yaml || echo config/baseline_config_performance_cost.yaml; }
for ps in $(awk '{n = split($3, s, ","); for (i = 1; i <= n; i++) print $1 ":" s[i]}' "$JOBS" | sort -u); do
  p=${ps%:*}; s=${ps#*:}; [ -f "$OUT/data/$p/seed${s}_split0.7/baseline_scores.json" ] && continue
  run python -m baselines.adaptors.avengerspro_adaptor --config "$(cfg $p)" --seed $s --split-ratio 0.7 --output-dir "$OUT/data/$p" > "$OUT/_adaptor.$p.$s.log" 2>&1 &
  [ "$(jobs -rp | wc -l)" -ge "$PAR" ] && wait -n
done
wait; run python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"                 # their router loads it; fetch once
i=0
for tag in "${@:-gte_prompt}"; do
  while read -r pool method seeds env; do
    ( export APPTAINERENV_AR_EMB=$tag APPTAINERENV_LRB_ENV=$env APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]}
      n=$tag.$pool.${method%%:*}.${seeds%%,*}${env:+.${env//[^A-Za-z0-9_=.]/_}}
      run python "$AR/code/lrb_pipeline.py" $pool $method "$OUT" ${seeds//,/ } > "$OUT/_run.$n.log" 2>&1; echo "$n exit $?" >> "$OUT/_status" ) &
    i=$((i+1)); [ "$(jobs -rp | wc -l)" -ge "$PAR" ] && wait -n
  done < "$JOBS"
done
wait; echo "LRB_DONE $(hostname -s)" >> "$OUT/_status"
