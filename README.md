# LLM-router

Can coding agents discover better LLM routing algorithms? Claude Code agents (Opus 5.5) get an offline routing
environment built from [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) (precomputed correctness of every
model on every query) and 100 minutes to design a router. The agent only runs at design time; the result is a plain
`router.py`, which is then scored inside LLMRouterBench's own pipeline.

Result (run r4, 2026-12-06, four agents): in the paper's setting (20 small models, 15 benchmarks, its five 70/30 splits)
the four routers reach AvgAcc 72.8-73.0, above every router the paper reports (best: Avengers 71.94) and just under its
Dataset Oracle (73.10). About half of that margin is also reached by a tuned KNN or logistic regression (72.3), and none
of the four passes the criterion fixed before the search: on the small pool no interval against the best baseline
excludes 0, and on an unseen 13-model pool logistic regression stays on top. Details: [RESULTS.md](RESULTS.md).

## Design
- **Pools**: `small` = 20 ~8B models x 15 benchmarks, 11,467 queries (the search pool); `flagship` = 13 API models x 10
  benchmarks (never shown to the agents).
- **What an agent sees** (`agent_base/`): the 8,021 queries of LLMRouterBench's seed-42 training part, with the paper's
  query embedding (gte-Qwen2-7B-instruct of the full prompt) and every model's 0/1 score. The 3,446 test queries of that
  split and the flagship pool stay in `hidden/`.
- **Router interface** (`agent_base/arlib.py`): `fit(train, ctx)` and `score(queries) -> [n, M]`. At routing time a router
  sees only the embedding, the question text and the prompt.
- **Agent evaluator** (`agent_base/evaluate.py`): the paper's protocol on the visible data. 10 development 70/30 splits,
  10 separate `--confirm` splits, router seeds, paired bootstrap against the stored picks of every baseline.
- **Prompt** (`harness/prompt_template.md`; as sent: `results/r4/prompt.md`): baseline table, what is already known, and
  the win criterion.
- **Sandbox** (`harness/run_agent.sh`): apptainer container that mounts only the agent's workspace; one agent per node.
- **Final scoring** (`code/node_lrb.sh`, `lrb_pipeline.py`, `lrb_compare.py`): every submitted router is refitted inside
  LLMRouterBench's adaptor and evaluation code, on the paper's 5 splits and 10 fresh ones with 3 router seeds, on both
  pools, next to LLMRouterBench's own Avengers and the full baseline sweep.
- **Criterion, fixed before the search**: a router wins only if its paired 95% interval against the best baseline (picked
  after the fact) lies above 0 on the 10 fresh splits of the small pool and on the flagship pool.

## Layout
| path | content |
|---|---|
| `agent_base/` | what an agent starts with: `arlib.py`, `evaluate.py`, k-means starter `router.py`, `baselines/` (data and baseline picks are generated) |
| `harness/` | prompt template, re-prompt text, sandbox launcher, re-prompt loop |
| `code/` | environment build, embedding, baselines, agent launch, progress and audit, scoring inside LLMRouterBench's pipeline, report scripts |
| `results/r4/` | per agent: submitted router, `NOTES.md`, every evaluated snapshot (`history/`), `eval_log.jsonl`; `compare.md` (final scoring), `paper_figure.*`, the exact prompt |
| `config.sh` | site paths (container, Claude Code binary, token file); override in `config.local.sh` |

`code/baselines/prev_agent.py` is the best router of an earlier search on a weaker setup. The agents had it as one of
the baselines. Earlier rounds (r1-r3) are in the git history only.

## Run
Needs apptainer, a container with numpy/scipy/pandas/scikit-learn/torch/transformers, the Claude Code binary and an
OAuth token file. Steps 3-6 run on GPU nodes, the python commands inside the container.

```bash
git clone https://github.com/ynulihao/LLMRouterBench.git        # 1. loader, configs, their pipeline
# 2. extract bench-release.tar.gz (HF: NPULH/LLMRouterBench) to raw/bench-release;
#    put Alibaba-NLP/gte-Qwen2-7B-instruct in models/; then:
python code/build_env.py                                         #    -> hidden/pools (needs pandas, pyyaml, loguru)
bash code/node_embed.sh gte_prompt=models/gte-Qwen2-7B-instruct:prompt   # 3. the paper's embedding (their API is not public)
python code/export_agent_data.py                                 #    -> agent_base/data
bash code/node_baselines.sh && python code/make_prompt.py 100    # 4. baseline picks -> agent_base/refs, harness/prompt.md
AGENT_CONTINUE=continue.md AGENT_THREADS=16 bash code/launch_nodes.sh r4 100 NODE0 NODE1 NODE2 NODE3   # 5. from the login node
python code/progress.py runs/r4; python code/audit.py runs/r4    #    progress; network calls, hard-coded names, edited scorer files
# copy runs/r4/agent*/work/{submission,history,eval_log.jsonl} to results/r4/agent*/, then:
python code/lrb_jobs.py r4 4 > jobs.txt && bash code/node_lrb.sh hidden/evals/lrb jobs.txt    # 6. final scoring
python code/lrb_compare.py results/r4/compare.md r4a             # 7. tables and verdict (login node)
python code/lrb_figure.py results/r4/paper_figure && python code/lrb_figure_plot.py results/r4/paper_figure
```

## Known issues
- The file names were tidied after the run (no `_v3` suffixes, `prev_agent` as a plain baseline). The report scripts
  were rerun afterwards; the node scripts (steps 3-6) were not.
- Raw data, embeddings, hidden splits, baseline picks and agent transcripts are not in the repo.
- The paper's trained routers (EmbedLLM, GraphRouter, RouterDC, MODEL-SAT) were not rerun; their numbers are the paper's.
