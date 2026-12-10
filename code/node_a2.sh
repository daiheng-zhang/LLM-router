#!/bin/bash
# Compute node. Paper analyses of agent2's router (a2_analysis.py) on the split files that node_lrb.sh wrote.
# usage: node_a2.sh OUT_DIR [MODE ...]      e.g. hidden/evals/lrb nn frac lobo      -> OUT_DIR/analysis/
source "$(dirname "$(readlink -f "$0")")/../config.sh"
OUT=$(readlink -f "$1"); shift; MODES=${*:-nn frac lobo}; T=${HE_THREADS:-8}; mkdir -p "$OUT/analysis"
S="42 999 2024 2025 3407 1 2 3 4 5 6 7 8 9 10"
export APPTAINERENV_AR=$AR APPTAINERENV_AR_THREADS=$T APPTAINERENV_OMP_NUM_THREADS=$T APPTAINERENV_OPENBLAS_NUM_THREADS=$T
run() { $AR_APPTAINER exec --nv --cleanenv -B "$AR" --pwd "$AR" "$AR_SIF" "$@" < /dev/null; }
i=0
go() {    # MODE POOL ROUTER_SEED SET LR_C SEEDS
  ( export APPTAINERENV_LRB_RSEED=$3 APPTAINERENV_A2_SET=$4 APPTAINERENV_LR_C=$5 APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]}
    run python "$AR/code/a2_analysis.py" "$OUT" $1 $2 $6 > "$OUT/analysis/_log.$1.$2.$3.$4" 2>&1; echo "$1 $2 $3 $4 exit $?" >> "$OUT/analysis/_status" ) &
  i=$((i+1))
}
for m in $MODES; do
  for p in small flagship; do
    c=1; [ $p = flagship ] && c=0.3                      # logistic regression: the better C of the main table in each pool
    case $m in
      nn)   for r in 0 1 2; do go nn $p $r a2 1 "$S"; done ;;
      frac) go frac $p 0 a2 1 "$S"; go frac $p 0 logreg $c "$S" ;;
      lobo) for r in 0 1 2; do go lobo $p $r a2 1 42; done; go lobo $p 0 logreg $c 42 ;;
    esac
  done
done
wait; echo "A2_DONE $(hostname -s)" >> "$OUT/analysis/_status"
