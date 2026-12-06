# Site settings, sourced by every shell script. Override by exporting a variable first or in config.local.sh (git-ignored).
AR=${AR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
[ -f "$AR/config.local.sh" ] && source "$AR/config.local.sh"
AR_SCRATCH=${AR_SCRATCH:-${SCRATCH:-$(dirname "$AR")}}
AR_APPTAINER=${AR_APPTAINER:-/opt/apps/tacc-apptainer/1.5.3/bin/apptainer}
AR_SIF=${AR_SIF:-$AR_SCRATCH/ptb-horizon/containers/standard.sif}   # python3 + numpy, scipy, pandas, scikit-learn, torch, transformers
AR_CLAUDE_BIN=${AR_CLAUDE_BIN:-$(readlink -f "$HOME/.local/bin/claude")}   # native Claude Code binary
AR_OAUTH_TOKEN_FILE=${AR_OAUTH_TOKEN_FILE:-$AR_SCRATCH/ptb-horizon/PostTrainBench/agents/claude_non_api_max/oauth_token}
AR_EMB_MODEL=${AR_EMB_MODEL:-$AR/models/Qwen3-Embedding-4B}
AR_LRB=${AR_LRB:-$AR/LLMRouterBench}                # clone of github.com/ynulihao/LLMRouterBench
AR_GPUS=($(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null))   # one UUID per GPU
export AR
