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

## Generalisation experiments (2026-12-09)
Two checks of RNCA+, the router of `results/r4/agent2` (`code/ablation_a2.py` is that router with switches for its parts),
with every setting as fixed on the small pool. Results: [results/extra/compare.md](results/extra/compare.md) and
[results/extra/cost_routerbench.md](results/extra/cost_routerbench.md); summary in [RESULTS.md](RESULTS.md).

- **A third pool, RouterBench** (`code/build_routerbench.py`): the 0-shot table of
  [RouterBench](https://huggingface.co/datasets/withmartian/routerbench), 11 models, the seven benchmarks of its paper
  (MMLU, HellaSwag, GSM8K, ARC-Challenge, Winogrande, MBPP, MT-Bench), 34,771 queries after dropping repeated prompts.
  Scores and costs are RouterBench's own. The 15 splits follow LLMRouterBench's procedure with the seeds of the other
  pools, and the files have its format, so the same pipeline scores the pool. The protocol was written down before any
  router ran on it. `prev_agent` is left out because it needs completion-token counts.
- **Three more embedding models** on all three pools: all-MiniLM-L6-v2 (22M parameters, 384-d), bge-large-en-v1.5 (335M,
  1024-d), both through `code/embed_enc.py` with the models' own sentence-transformers settings, and
  gte-Qwen2-1.5B-instruct (1536-d) through `code/embed.py`. Tags: `minilm_prompt`, `bgel_prompt`, `gte15_prompt`.

```bash
bash code/fetch_extra.sh                                         # RouterBench table and the three models (login node)
python -I code/build_routerbench.py hidden/evals/lrb             # pool files and split files (the table is a pickle)
mkdir -p hidden/evals/lrb_gen && ln -s ../lrb/data hidden/evals/lrb_gen/data
python code/extra_jobs.py main > logs/jobs_extra_main.txt && python code/extra_jobs.py emb > logs/jobs_extra_emb.txt
bash code/node_extra.sh hidden/evals/lrb_gen logs/jobs_extra_main.txt logs/jobs_extra_emb.txt     # GPU node: embed, score
bash code/node_cost_extra.sh hidden/evals/lrb_gen                # GPU node: performance-cost setting on RouterBench
python code/extra_compare.py                                     # login node -> results/extra/compare.{md,json}
LRB_COST_POOL=routerbench LRB_PARETO_SET=a2full,a2nca,knn160,avpro64t1 python code/lrb_cost_compare.py results/extra/cost_routerbench.md a2 hidden/evals/lrb_gen
LRB_PARETO_SET=r4a2,knn160,avpro64t1 python code/lrb_cost_compare.py results/r4/cost_compare.md r4a      # flagship pool, with ParetoDist among these three
```

`code/ablation_a2.py`, `a2_analysis.py`, `a2_time.py` and `node_a2.sh` are the ablation and analysis runs of the same
router (variants through `A2_VARIANT`).

## Known issues
- The file names were tidied after the run (no `_v3` suffixes, `prev_agent` as a plain baseline). The report scripts
  were rerun afterwards; the node scripts (steps 3-6) were not.
- Raw data, embeddings, hidden splits, baseline picks and agent transcripts are not in the repo.
- The paper's trained routers (EmbedLLM, GraphRouter, RouterDC, MODEL-SAT) were not rerun; their numbers are the paper's.
