#!/bin/bash
# Compute node. Performance-cost setting on RouterBench: the steps of node_cost.sh with LRB_COST_POOL=routerbench and the
# routers of the generalisation experiment. Needs hidden/pools/routerbench_emb_gte_prompt.npy (node_extra.sh) and the split
# files under OUT_DIR/data/routerbench (build_routerbench.py). Finished files are skipped.
# usage: node_cost_extra.sh OUT_DIR       e.g. hidden/evals/lrb_gen   -> OUT_DIR/cost/, then on the login node
#        LRB_COST_POOL=routerbench python code/lrb_cost_compare.py results/extra/cost_routerbench.md a2 hidden/evals/lrb_gen
source "$(dirname "$(readlink -f "$0")")/../config.sh"
OUT=$(readlink -f "$1"); T=${HE_THREADS:-8}; PAR=${PP_PAR:-16}; B=code/baselines; A=code/ablation_a2.py; mkdir -p "$OUT/cost"
GPAR=${GPU_PAR:-6}      # the a2* routers score on the GPU with a [test x train] distance matrix (about 5 GB each): a few per card
[ -f "$AR/hidden/pools/routerbench_emb_gte_prompt.npy" ] || { echo "COST_FAILED no routerbench embedding" >> "$OUT/cost/_status"; exit 1; }
CHUNKS=("42 999 2024 2025 3407" "1 2 3 4 5" "6 7 8 9 10")
export APPTAINERENV_AR=$AR APPTAINERENV_AR_LRB=$AR_LRB APPTAINERENV_AR_THREADS=$T APPTAINERENV_OMP_NUM_THREADS=$T APPTAINERENV_OPENBLAS_NUM_THREADS=$T
export APPTAINERENV_TIKTOKEN_CACHE_DIR=$AR/hidden/tiktoken APPTAINERENV_LRB_COST_POOL=routerbench
run() { $AR_APPTAINER exec --nv --cleanenv -B "$AR" --pwd "$AR_LRB" "$AR_SIF" "$@" < /dev/null; }
for c in "${CHUNKS[@]}"; do run python "$AR/code/lrb_cost_scores.py" "$OUT" prep $c > "$OUT/cost/_prep.${c%% *}.log" 2>&1 & done; wait
JOBS=("a2full:$A|A2_VARIANT=full|0 1 2" "a2nca:$A|A2_VARIANT=nca|0 1 2" "a2ncabce:$A|A2_VARIANT=ncabce|0 1 2"      # NAME:router.py|LRB_ENV|router seeds
      "best_single:$B/best_single.py||0" "logreg:$B/logreg.py|LR_C=0.3|0" "logreg1:$B/logreg.py|LR_C=1|0" "knn80:$B/knn.py|KNN_K=80|0"
      "knn160:$B/knn.py|KNN_K=160|0" "dsroute1:$B/dsroute.py|DS_C=1|0" "cluster64:$B/cluster.py|CL_K=64|0 1 2")
i=0
for j in "${JOBS[@]}"; do IFS='|' read -r m env rs <<< "$j"; lim=$PAR; [[ $m == a2* ]] && lim=$GPAR
  for r in $rs; do for c in "${CHUNKS[@]}"; do
    ( export APPTAINERENV_LRB_ENV="$env${env:+,}LRB_RSEED=$r" APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]}
      n=${m%%:*}.$r.${c%% *}; run python "$AR/code/lrb_cost_scores.py" "$OUT" "$m" $c > "$OUT/cost/_run.$n.log" 2>&1; echo "$n exit $?" >> "$OUT/cost/_status" ) &
    i=$((i+1)); while [ "$(jobs -rp | wc -l)" -ge "$lim" ]; do wait -n; done
  done; done
done
for tk in 1 3; do for r in 0 1 2; do for c in "${CHUNKS[@]}"; do
  ( export APPTAINERENV_LRB_RSEED=$r APPTAINERENV_CUDA_VISIBLE_DEVICES=
    n=avpro${AVPRO_K:-64}t$tk.$r.${c%% *}; run python "$AR/code/lrb_cost_avpro.py" "$OUT" ${AVPRO_K:-64} $tk $c > "$OUT/cost/_run.$n.log" 2>&1; echo "$n exit $?" >> "$OUT/cost/_status" ) &
  [ "$(jobs -rp | wc -l)" -ge "$PAR" ] && wait -n
done; done; done
wait; echo "COST_DONE $(hostname -s)" >> "$OUT/cost/_status"
