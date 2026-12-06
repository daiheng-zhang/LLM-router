# LLM-router

Can coding agents discover better LLM routing algorithms? Claude Code agents (Opus 5.5) get an offline routing
environment built from [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) (precomputed correctness of every
model on every query) and one hour to design a router. The agent only runs at design time; the result is a plain
`router.py`. Focus: queries that only 1-3 models in the pool answer correctly ("rare experts").

Result (round r3, 2026-12-06, search on the LLMRouterBench paper metric): the router in `results/r3/agent3/` is above
every baseline we implemented under the paper protocol, AvgAcc 72.7 vs 72.1 on the 20-model pool and 69.7 vs 69.3 on an
unseen 13-model pool (15 splits). It does not win with half the training data or on unseen benchmarks. Ablation,
robustness and caveats: [RESULTS.md](RESULTS.md).

## Design
- **Search pool**: 20 ~8B models x 15 benchmarks, 11,467 queries. Test = LLMRouterBench's own 70/30 split (seed 42);
  the 70% is split again into `fit` / `val` for the agent.
- **Router interface** (`agent_base/arlib.py`): `fit(train, ctx)` and `score(queries) -> [n, M]`. At routing time a
  router sees only the embedding (Qwen3-Embedding-4B), question text and prompt.
- **Objective**: `J = avg_acc + 0.5 * rare_recall@1`; agents search with 5-fold CV (`agent_base/evaluate.py`).
- **Hidden scoring** (`code/hidden_eval.py`): test split, leave-one-benchmark-out on it, and a different pool
  (13 API models, 10 benchmarks) the agents never see.
- **Sandbox** (`harness/run_agent.sh`): apptainer container that mounts only the agent's workspace, one GPU each.
- **Round r3** searched on the paper's AvgAcc under its protocol instead of J (five 70/30 splits, `code/paper_splits.py`,
  `code/paper_protocol.py`); its prompt is `results/r3/prompt.md`. The r3 search workspace is not in the repo.

## Layout
| path | content |
|---|---|
| `agent_base/` | what an agent starts with: `arlib.py`, `evaluate.py`, KNN starter `router.py` (data is generated) |
| `harness/` | task prompt template, sandbox launcher, re-prompt loop |
| `code/` | environment build, embeddings, baselines, hidden scoring, bootstrap analysis, audit |
| `results/r3/` | agent3: submitted router, `NOTES.md`, every evaluated snapshot (`history/`), `eval_log.jsonl`, hidden-test JSON; ablation tables; the exact prompt |
| `config.sh` | site paths (container, Claude Code binary, token file); override in `config.local.sh` |

## Run
Needs apptainer, a container with numpy/scipy/pandas/scikit-learn/torch/transformers, the Claude Code binary and an
OAuth token file. Steps 3-6 run on a GPU node.

```bash
git clone https://github.com/ynulihao/LLMRouterBench.git        # 1. loader + configs
# 2. download bench-release.tar.gz (HF: NPULH/LLMRouterBench) and extract it to raw/bench-release;
#    put Qwen/Qwen3-Embedding-4B in models/; then:
python code/build_env.py                                         #    -> hidden/pools (needs pandas, pyyaml, loguru)
bash code/node_embed.sh                                          # 3. embeddings + agent_base/data
bash code/node_baselines.sh && python code/make_prompt.py 60     # 4. baseline CV table -> harness/prompt.md
bash code/launch_agents.sh run1 60 4                             # 5. 4 agents, 60 min
bash code/node_hidden_eval.sh hidden/evals/run1 agent0=runs/run1/agent0/work/submission/router.py   # 6. one spec per router
python code/analyze.py out.md knn80 knn80=hidden/evals/baselines/knn80 agent0=hidden/evals/run1/agent0   # paired bootstrap
python code/audit.py runs/run1                                   # network calls, hard-coded names, edited scorer files
```

## Known issues
- The re-prompt loop in `harness/solve.sh` restarts an agent that ends its turn early; one agent ended 140 near-empty
  turns this way. Stop after a few turns without tool calls before running again.
- `code/node_embed.sh` was reorganised after the run and not re-run (re-embedding would change the numbers slightly).
- Raw data, embeddings, hidden splits and agent transcripts are not in the repo.
