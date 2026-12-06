#!/bin/bash
# Run inside the container: CV sweep for baselines using the agent evaluator on a scratch copy.
set -u
AR=${AR:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; B=$AR/code/baselines; W=$AR/runs/baseline_ws
rm -rf $W; mkdir -p $W; cp -r $AR/agent_base/* $W/
cd $W; export AR_THREADS=32 OMP_NUM_THREADS=32
run() { tag=$1; shift; env "$@" python evaluate.py --router $B/${tag%%:*}.py --mode cv --tag "$tag" > /dev/null 2>&1 & }
run best_single; run random_router
for k in 10 20 40 80 160; do run knn:k$k KNN_K=$k; done
for t in 0.02 0.05; do for k in 40 160; do run knn:k${k}t$t KNN_K=$k KNN_T=$t; done; done
wait
for K in 16 32 64 128; do run cluster:K$K CL_K=$K; done
for C in 0.3 1 3; do run logreg:C$C LR_C=$C; done
wait
python - <<'PY'
import json
for l in open('eval_log.jsonl'):
    r = json.loads(l); c = r['cv']
    print(f"{r['tag']:18s} J={c['J']:.4f} avg_acc={c['avg_acc']:.4f} rare@1={c['rare_recall@1']:.4f} rare@3={c['rare_recall@3']:.4f} rare@5={c['rare_recall@5']:.4f} oracle={c['oracle_avg_acc']:.4f} best_single={c['best_single_avg_acc']:.4f} fit={r['fit_s_max']}s")
PY
