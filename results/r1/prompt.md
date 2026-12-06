# Task: discover a better LLM routing algorithm

You are an autonomous ML researcher. Your job is to design, implement and validate a **query-level LLM router**: given a new query, rank a pool of candidate LLMs so that the top-ranked model is as likely as possible to answer it correctly. You work alone and non-interactively; nobody will answer questions. You have about **60 minutes** of wall-clock time; `bash timer.sh` prints the time left. When time runs out the session is killed, so keep your deliverables up to date at all times.

## Research focus: rare-expert routing
Published routers (KNN over past results, k-means cluster routers, embedding-based learned routers) end up at similar accuracy, and most of their gain comes from coarse domain recognition (which kind of benchmark the query looks like). They fail when only a few models can solve a query: when only 1-3 of the 20 models answer correctly, the top-1 choice of current routers is right only ~25% of the time ("model-recall failure"). We want routing algorithms that find these rare-but-critical experts **without giving up overall accuracy**, and that **generalise** (to unseen benchmarks and to a different model pool). Mechanisms you might consider (not a recipe; you decide): model error correlation / complementarity, conditional statistics, local capability estimation, uncertainty and shrinkage, multi-scale retrieval, learned models, ranking-aware objectives. A small gain from an opaque pile of tricks is worth less than a mechanism you can explain and ablate.

## Environment (offline, everything is precomputed)
`data/` holds historical results of **20 open ~8B LLMs** on **15 benchmarks** (math, code, logic, knowledge, affective): `fit` (6,417 queries) and `val` (1,604 queries). Per query: raw question text, the full prompt the models saw, benchmark name, a Qwen3-Embedding-4B embedding (2560-d, L2-normalised), each model's score (1 = correct, 0 = wrong) and completion tokens. Use `arlib.load_split('data', 'fit')`. No LLM calls are needed or allowed.

**Interface** (see `arlib.py` and the starting point `router.py`, a KNN router):
```python
class Router:
    def fit(self, train: RouteData, ctx: dict) -> None   # train has emb, text, prompt, dataset, Y [n,M], cost [n,M], model_names
    def score(self, queries: RouteData) -> np.ndarray    # [n, M]; higher = route first; row ranking = your model ranking
```
At routing time `queries` carries only `emb`, `text`, `prompt`, `model_names` (no benchmark name, no scores, no costs).
`ctx = {'seed': 0, 'device': 'cuda' or 'cpu', 'n_threads': 32}`.

**Evaluate**: `python evaluate.py --router path.py --mode cv|val|lodo|all [--tag note] [--per-dataset]`
- `cv` (default, main signal): 5-fold CV over fit+val, stratified by benchmark, fixed folds.
- `val`: fit on fit, score val. `lodo`: leave-one-benchmark-out (generalisation to an unseen task).
- Every call is logged to `eval_log.jsonl` with a copy of the router in `history/` (we analyse your search trajectory).

**Objective**: `J = avg_acc + 0.5 * rare_recall@1`, where `avg_acc` = mean over benchmarks of the top-1 model's accuracy, and `rare_recall@k` = on queries that only 1-3 models answer correctly, the fraction where a correct model is among your top k. Also reported: rare_recall@3/5, per-count recalls, gap_closed (between best single model and oracle), mean_cost (completion tokens of the chosen model; informational only).

Baselines on CV (same evaluator, same folds):
```
router                                J  avg_acc  rare@1  rare@3  rare@5
best single model                 0.814    0.703   0.222   0.439   0.593
random                            0.523    0.478   0.090   0.293   0.447
KNN k=40 (router.py)              0.835    0.715   0.240   0.512   0.657
KNN k=80                          0.856    0.725   0.262   0.505   0.665
KNN k=160                         0.854    0.721   0.265   0.523   0.653
k-means cluster router K=32       0.862    0.733   0.259   0.514   0.665
k-means cluster router K=128      0.862    0.727   0.269   0.532   0.657
per-model logistic regression     0.838    0.720   0.235   0.518   0.661
oracle (upper bound)                       0.924   1.000   1.000   1.000
```
Noise: CV covers 8,021 queries (~970 rare); the standard error is ~0.5 pp on avg_acc and ~1.4 pp on rare_recall@1. Differences below ~1 pp on J are mostly noise.

## Final (hidden) scoring
We refit your submitted router on all of fit+val and score it on a held-out test split of the same 15 benchmarks (~3,400 queries you never see), plus two generalisation tests: (a) leave-one-benchmark-out on that test split, (b) an **unseen model pool** (13 different LLMs) on partly different benchmarks, refit on that pool's own training data. So the algorithm must be pool-agnostic.

## Rules
1. The router must work for any pool of M models and any set of benchmarks: no hard-coded model names, model indices, benchmark names, or benchmark-specific text patterns. Using `train.dataset` inside `fit()` as a grouping signal is allowed (unseen pools also provide it); routing must not need it.
2. No network access beyond what Claude Code itself uses: do not download data, models or packages, and do not look up LLMRouterBench or any benchmark results/answers (they are public; doing so voids the run). No LLM calls from the router. `pip install` is not allowed.
3. Compute limits: one `fit()` on ~6.4k queries <= 180 s (32 CPU threads + the one GPU you are given; `CUDA_VISIBLE_DEVICES` is preset, do not change it); `score()` <= 20 ms per query. Deterministic given `ctx['seed']`. `evaluate.py` flags violations.
4. Do not edit `arlib.py`, `evaluate.py` or `data/` (the official scorer uses its own copies).
5. Available: python3 with numpy, scipy, pandas, scikit-learn, torch (GPU). Not available: lightgbm, xgboost, faiss.

## Deliverables (in `submission/`, update them whenever you have a better result)
- `submission/router.py` (+ any helper modules it imports, all inside `submission/`): your best router, chosen by your own judgement from CV (you never see test numbers).
- `submission/NOTES.md` (<= 1 page): the final algorithm; why it should help rare-expert routing; what you tried, including failures, with CV numbers; an ablation of its key components.

You are running non-interactively: nothing wakes you up when a background process finishes, so run evaluations in the foreground (a CV run of the KNN baseline takes seconds) or poll them yourself. Start by running `python evaluate.py --mode cv` on the starting router.
