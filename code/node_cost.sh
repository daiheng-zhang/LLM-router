#!/bin/bash
# Compute node. Performance-cost setting on the flagship pool: score matrices of every router (lrb_cost_scores.py) and
# LLMRouterBench's own Avengers-Pro over alpha (lrb_cost_avpro.py). Needs the adaptor files of node_lrb.sh (OUT_DIR/data).
# usage: node_cost.sh OUT_DIR ROUND N_AGENTS     e.g. hidden/evals/lrb r4 4   -> OUT_DIR/cost/, then lrb_cost_compare.py
source "$(dirname "$(readlink -f "$0")")/../config.sh"
OUT=$(readlink -f "$1"); RND=$2; N=$3; T=${HE_THREADS:-8}; PAR=${PP_PAR:-16}; B=code/baselines; mkdir -p "$OUT/cost"
CHUNKS=("42 999 2024 2025 3407" "1 2 3 4 5" "6 7 8 9 10")
export APPTAINERENV_AR=$AR APPTAINERENV_AR_LRB=$AR_LRB APPTAINERENV_AR_THREADS=$T APPTAINERENV_OMP_NUM_THREADS=$T APPTAINERENV_OPENBLAS_NUM_THREADS=$T
export APPTAINERENV_TIKTOKEN_CACHE_DIR=$AR/hidden/tiktoken
run() { $AR_APPTAINER exec --nv --cleanenv -B "$AR" --pwd "$AR_LRB" "$AR_SIF" "$@" < /dev/null; }
for c in "${CHUNKS[@]}"; do run python "$AR/code/lrb_cost_scores.py" "$OUT" prep $c > "$OUT/cost/_prep.${c%% *}.log" 2>&1 & done; wait
JOBS=()      # NAME:router.py|LRB_ENV|router seeds
for i in $(seq 0 $((N-1))); do JOBS+=("${RND}a$i:results/$RND/agent$i/submission/router.py||0 1 2"); done
JOBS+=("best_single:$B/best_single.py||0" "logreg:$B/logreg.py|LR_C=0.3|0" "logreg1:$B/logreg.py|LR_C=1|0" "knn80:$B/knn.py|KNN_K=80|0"
       "knn160:$B/knn.py|KNN_K=160|0" "dsroute1:$B/dsroute.py|DS_C=1|0" "cluster64:$B/cluster.py|CL_K=64|0 1 2" "prev_agent:$B/prev_agent.py||0 1 2")
i=0
for j in "${JOBS[@]}"; do IFS='|' read -r m env rs <<< "$j"
  for r in $rs; do for c in "${CHUNKS[@]}"; do
    ( export APPTAINERENV_LRB_ENV="$env${env:+,}LRB_RSEED=$r" APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]}
      n=${m%%:*}.$r.${c%% *}; run python "$AR/code/lrb_cost_scores.py" "$OUT" "$m" $c > "$OUT/cost/_run.$n.log" 2>&1; echo "$n exit $?" >> "$OUT/cost/_status" ) &
    i=$((i+1)); [ "$(jobs -rp | wc -l)" -ge "$PAR" ] && wait -n
  done; done
done
for tk in 1 3; do for r in 0 1 2; do for c in "${CHUNKS[@]}"; do
  ( export APPTAINERENV_LRB_RSEED=$r APPTAINERENV_CUDA_VISIBLE_DEVICES=
    n=avpro${AVPRO_K:-64}t$tk.$r.${c%% *}; run python "$AR/code/lrb_cost_avpro.py" "$OUT" ${AVPRO_K:-64} $tk $c > "$OUT/cost/_run.$n.log" 2>&1; echo "$n exit $?" >> "$OUT/cost/_status" ) &
  [ "$(jobs -rp | wc -l)" -ge "$PAR" ] && wait -n
done; done; done
wait; echo "COST_DONE $(hostname -s)" >> "$OUT/cost/_status"
