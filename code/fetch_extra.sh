#!/bin/bash
# Login node. Data and weights for the generalisation experiments (public, no token needed):
#   raw/routerbench/routerbench_0shot.pkl      RouterBench (Hu et al., 2024), zero-shot table: 36,497 prompts x 11 models
#   models/<name>                              three more embedding models, smaller than gte-Qwen2-7B-instruct
# usage: bash code/fetch_extra.sh
source "$(dirname "$(readlink -f "$0")")/../config.sh"
get() { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || curl -sSfL --retry 5 --retry-delay 5 -C - -o "$2" "$1" || echo "FAIL $2"; }
H=https://huggingface.co
get $H/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl "$AR/raw/routerbench/routerbench_0shot.pkl"
ST="config.json modules.json sentence_bert_config.json config_sentence_transformers.json 1_Pooling/config.json tokenizer.json tokenizer_config.json special_tokens_map.json"
for f in $ST vocab.txt model.safetensors; do
  get $H/sentence-transformers/all-MiniLM-L6-v2/resolve/main/$f "$AR/models/all-MiniLM-L6-v2/$f"
  get $H/BAAI/bge-large-en-v1.5/resolve/main/$f "$AR/models/bge-large-en-v1.5/$f"
done
for f in $ST generation_config.json added_tokens.json merges.txt vocab.json model.safetensors.index.json; do
  get $H/Alibaba-NLP/gte-Qwen2-1.5B-instruct/resolve/main/$f "$AR/models/gte-Qwen2-1.5B-instruct/$f"
done
for i in 1 2; do get $H/Alibaba-NLP/gte-Qwen2-1.5B-instruct/resolve/main/model-0000$i-of-00002.safetensors "$AR/models/gte-Qwen2-1.5B-instruct/model-0000$i-of-00002.safetensors" & done
wait; echo FETCH_DONE
