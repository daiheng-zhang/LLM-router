#!/bin/bash
# Compute node. Generalisation experiments: RouterBench as a third pool, and three more embedding models on all three pools.
# Step 1 embeds every (pool, embedding) pair that has no file yet, one model per GPU. Step 2 scores the job lists of
# extra_jobs.py through node_lrb.sh: the main list under the paper's embedding, the short list under the other three.
# Finished pieces are skipped, so rerun it until OUT_DIR/_status ends with EXTRA_DONE.
# usage: node_extra.sh OUT_DIR JOBS_MAIN JOBS_EMB     e.g. hidden/evals/lrb_gen logs/jobs_extra_main.txt logs/jobs_extra_emb.txt
#        OUT_DIR/data must hold the split files of small and flagship (node_lrb.sh) and of routerbench (build_routerbench.py).
source "$(dirname "$(readlink -f "$0")")/../config.sh"
OUT=$(readlink -f "$1"); JM=$(readlink -f "$2"); JE=$(readlink -f "$3"); P=$AR/hidden/pools; L=/tmp/$USER-ar-models
mkdir -p "$OUT" "$AR/hidden/evals/emb" $L; POOLS="small flagship routerbench"
emb() {      # emb GPU_INDEX SCRIPT MODEL TAG: embed the pools that have no <pool>_emb_<TAG>.npy
  local miss=""; for p in $POOLS; do [ -f "$P/${p}_emb_$4.npy" ] || miss="$miss,$p"; done; [ -z "$miss" ] && return 0
  [ -d "$L/$3" ] || cp -rL "$AR/models/$3" "$L/$3"
  APPTAINERENV_AR=$AR APPTAINERENV_EMB_POOLS=${miss#,} APPTAINERENV_CUDA_VISIBLE_DEVICES=${AR_GPUS[$(($1 % ${#AR_GPUS[@]}))]} \
    $AR_APPTAINER exec --nv --cleanenv -B "$AR" "$AR_SIF" python "$AR/code/$2" "$L/$3" $4 prompt >> "$AR/hidden/evals/emb/_embed_$4.extra.log" 2>&1 < /dev/null
  echo "embed $4 (${miss#,}) exit $?" >> "$OUT/_status"
}
emb 0 embed.py gte-Qwen2-7B-instruct gte_prompt &
emb 1 embed.py gte-Qwen2-1.5B-instruct gte15_prompt &
( emb 2 embed_enc.py all-MiniLM-L6-v2 minilm_prompt; emb 2 embed_enc.py bge-large-en-v1.5 bgel_prompt ) &
wait
for t in gte_prompt gte15_prompt minilm_prompt bgel_prompt; do for p in $POOLS; do
  [ -f "$P/${p}_emb_$t.npy" ] || { echo "EXTRA_FAILED no ${p}_emb_$t.npy" >> "$OUT/_status"; exit 1; }
done; done
bash "$AR/code/node_lrb.sh" "$OUT" "$JM" gte_prompt
bash "$AR/code/node_lrb.sh" "$OUT" "$JE" minilm_prompt bgel_prompt gte15_prompt
echo "EXTRA_DONE $(hostname -s)" >> "$OUT/_status"
