#!/bin/bash
# Compute node: embed both pools with other models / text fields (embed_alt.py), one GPU per spec, in parallel.
# usage: node_embed_alt.sh TAG=MODEL_DIR:FIELD[:MAX_TOKENS] ...     e.g. gte_prompt=models/gte-Qwen2-7B-instruct:prompt
# Weights are read from /tmp/$USER-ar-models/<name> (copied there first if missing). Logs: hidden/evals/emb/_embed_<TAG>.log
source "$(dirname "$(readlink -f "$0")")/../config.sh"
mkdir -p "$AR/hidden/evals/emb" /tmp/$USER-ar-models; i=0
for spec in "$@"; do
  tag=${spec%%=*}; IFS=: read -r mdl field maxt <<< "${spec#*=}"; LOCAL=/tmp/$USER-ar-models/$(basename "$mdl")
  [ -d "$LOCAL" ] || cp -r "$(readlink -f "$mdl")" "$LOCAL"
  ( export APPTAINERENV_AR=$AR APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$((i % ${#AR_GPUS[@]}))]} APPTAINERENV_EMB_CHECK_AGAINST=${EMB_CHECK_AGAINST:-}
    $AR_APPTAINER exec --nv --cleanenv -B "$AR" "$AR_SIF" python "$AR/code/embed_alt.py" "$LOCAL" "$tag" "$field" ${maxt:-25000} > "$AR/hidden/evals/emb/_embed_$tag.log" 2>&1
    echo "$tag exit $?" >> "$AR/hidden/evals/emb/_embed_status" ) &
  i=$((i+1))
done
wait; echo EMBED_ALT_DONE >> "$AR/hidden/evals/emb/_embed_status"
