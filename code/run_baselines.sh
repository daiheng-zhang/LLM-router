#!/bin/bash
# Run inside the container: baseline sweep with the agent evaluator (agent_base: paper embedding, seeds, confirm splits).
# Writes agent_base/refs/<name>.npz with the picks on the 10 development splits ('top') and the 10 confirm splits
# ('top_confirm'); k-means routers and prev_agent get 3 seeds, the others are seed-free.
set -u
AR=${AR:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; W=$AR/runs/baseline_ws; REFS=$AR/agent_base/refs
rm -rf $W; mkdir -p $W $REFS; cp -rL $AR/agent_base/. $W/; rm -rf $W/refs $W/history $W/eval_log.jsonl; B=$W/baselines; cd $W
run() { name=$1; file=$2; seeds=$3; jobs=$4; th=$5; shift 5
  ( export AR_THREADS=$th OMP_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th MKL_NUM_THREADS=$th
    env "$@" python evaluate.py --router $B/$file.py --splits 10 --seeds $seeds --jobs $jobs --ref none --tag "$name" --save-picks $REFS/$name.npz > $W/$name.log 2>&1
    env "$@" python evaluate.py --router $B/$file.py --confirm --jobs $jobs --ref none --tag "$name" --save-picks $REFS/$name.npz >> $W/$name.log 2>&1 ) & }
run best_single best_single 1 2 2
for k in 10 20 40 80 160; do run knn$k knn 1 4 4 KNN_K=$k; done
for K in 16 30 32 64 128; do run cluster$K cluster 3 4 4 CL_K=$K; done
wait
for C in 0.3 1 3; do run logreg$C logreg 1 8 3 LR_C=$C; done
for C in 1 10; do run dsroute$C dsroute 1 8 3 DS_C=$C; done
run prev_agent prev_agent 3 8 3
wait
grep -L '"mode": "confirm"' $W/*.log | sed 's/^/INCOMPLETE /'; echo BASELINES_V3_DONE
