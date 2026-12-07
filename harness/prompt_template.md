# Task: find an LLM routing algorithm that beats the published baselines

You are an autonomous ML researcher. Your job is to design, implement and validate a **query-level LLM router**: given a new query, rank a pool of candidate LLMs so that the top-ranked model is as likely as possible to answer it correctly. You work alone and non-interactively; nobody will answer questions. You have about **__MINUTES__ minutes** of wall-clock time; `bash timer.sh` prints the time left. When time runs out the session is killed, so keep your deliverables up to date at all times.

## Goal
LLMRouterBench (Findings of ACL 2026) evaluated the published routers under one protocol and found that they collapse to the same accuracy, just below the "Dataset Oracle" (always use the single model that is best on that benchmark). Reported AvgAcc on its full benchmark (20 open ~8B LLMs, 15 benchmarks, mean of five 70/30 splits):
```
Random 48.79 | Best Single 68.01 | RouterDC 61.33 | GraphRouter 70.29 | EmbedLLM 71.24 | MODEL-SAT 71.88
Avengers (k-means cluster router) 71.94 | Dataset Oracle 73.10 | Oracle (any model correct) 91.64
```
**Find a router whose AvgAcc is reliably above every baseline in the table below, under the same protocol and with the same query embedding the paper uses.** Nobody has done this yet: see "What is already known". A gain you can explain and ablate is worth more than an opaque pile of tricks, and a gain that does not survive fresh splits and other seeds is worth nothing. An honest "no reliable gain, and here is why" is a valid outcome; a claimed win that disappears in the final scoring is the worst one.

## Environment (offline, everything is precomputed)
`data/` holds historical results of **20 open ~8B LLMs** on **15 benchmarks** (math, code, logic, knowledge, affective): 8,021 queries in two files, `fit` (6,417) and `val` (1,604); the evaluator uses them together. Per query: raw question text, the full prompt the models saw, benchmark name, the paper's query embedding (gte-Qwen2-7B-instruct of the full prompt, 3584-d, L2-normalised), each model's score (1 = correct, 0 = wrong) and completion tokens. `evaluate.load_data()` returns all of it. No LLM calls are needed or allowed.

**Interface** (see `arlib.py`; the starting point `router.py` is the k-means cluster router with K=64):
```python
class Router:
    def fit(self, train: RouteData, ctx: dict) -> None   # train has emb, text, prompt, dataset, Y [n,M], cost [n,M], model_names
    def score(self, queries: RouteData) -> np.ndarray    # [n, M]; higher = route first; row ranking = your model ranking
```
At routing time `queries` carries only `emb`, `text`, `prompt`, `model_names` (no benchmark name, no scores, no costs).
`ctx = {'seed': int, 'device': 'cuda' or 'cpu', 'n_threads': 16}`. All randomness must come from `ctx['seed']`.

**Evaluate** (the paper's protocol on your data): `python evaluate.py --router path.py [--splits 5] [--seeds 1] [--confirm] [--ref cluster32,knn160,logreg0.3] [--jobs 4] [--tag note] [--per-dataset]`
- Random 70/30 splits per benchmark with fixed seeds (default 5; `--splits 10` adds splits 5-9); fit on the 70%, route the 30%.
- `--seeds R`: every split is run with R router seeds; each run gets `ctx['seed']` and the training rows in a different random order. Metrics are averaged over seeds.
- `--confirm`: 10 further splits that development calls never touch, 3 seeds each. Use it to check a candidate, not to tune on: it is your only unbiased estimate, and every call is counted in the log.
- Metrics in percent, paper definitions: **AvgAcc** (mean over benchmarks of top-1 accuracy; the objective), Gain@B (mean per-benchmark relative gain over the best single model), Gain@R (same over random routing), Gap@O (mean per-benchmark relative gap to the oracle), and hard@1/3/5 (queries that only 1-3 models answer correctly: is a correct model in your top k).
- `vs`: paired difference to reference routers on the same splits, `[point, 2.5%, 97.5%]`, from a bootstrap over queries and over the seeds of both routers. `--ref` takes names from `refs/` (picks of every baseline below, for the development and the confirm splits) or paths to picks of your own earlier runs (`history/*.npz`), so you can also compare two of your routers directly.
- Every call is logged to `eval_log.jsonl` with a copy of the router in `history/` (we analyse your search trajectory).

Baselines with this evaluator (code in `baselines/`, hyper-parameters via the environment variables shown there; k-means rows and prev_agent are means of 3 seeds, sd = their spread over seeds):
```
__BASELINES__
```

## What is already known
- **The benchmark is easy to recognise, and that is most of the game.** The benchmark of a query can be predicted almost perfectly from its prompt or embedding. Routing each query to the best model of its (predicted) benchmark is `dsroute`; k-means, KNN and per-model logistic regression on this embedding end up at the same level, 0.4 to 1.1 points under the Dataset Oracle.
- **A previous search (same task, a weaker query embedding) did not get past that level.** Its best router is `baselines/prev_agent.py` (ref `prev_agent`): benchmark posterior from the prompt, per-(benchmark, model) logistic curves in an estimated query difficulty, blended with a k-means expert. In the final scoring with this embedding it only ties the best simple baselines. Its own ablation: nearly all of its value is the benchmark conditioning, the difficulty curves add about 0.3, and plugging in the true difficulty adds nothing more.
- **So a win has to come from somewhere else**: from knowing which model is right for *this query within its benchmark*. About 18 points separate the Dataset Oracle from the Oracle; no known router captures any of it reliably.
- **Noise is as large as the differences.** One split tests ~2,400 queries; AvgAcc moves by ~0.8 points between splits. A k-means router moves by 1-2 points on a single split and ~0.3 on a 10-split mean when only its seed or the row order changes, and the last round's winner looked 0.2 better than it was because the best of several seeds and variants was reported. Decide with `--seeds 3` on 10 splits, confirm with `--confirm`, and prefer mechanisms with few tuned constants.

**Compute.** You have this whole node: 144 CPU cores and 4 GPUs. `evaluate.py` spreads its (split, seed) runs over `--jobs` worker processes (default 4, at most 8), each with 16 CPU threads and one GPU, and you can run several evaluations at once in the background; nothing notifies you when a background process ends.

## Final (hidden) scoring
We refit your submitted router inside LLMRouterBench's own evaluation code on the full benchmark (11.5k queries, about 30% of which you never see): the paper's five 70/30 splits plus ten fresh ones, three router seeds each, against the paper's own Avengers implementation and the full sweep of every baseline family above. The same is done on an **unseen model pool** (13 flagship LLMs, 10 partly different benchmarks; refit on that pool's own training data), so the algorithm must be pool-agnostic. **The submission counts as a win only if, on the ten fresh splits and on the unseen pool, its paired interval against the best baseline (picked after the fact) lies above 0.**

## Rules
1. The router must work for any pool of M models and any set of benchmarks: no hard-coded model names, model indices, benchmark names, or benchmark-specific text patterns. Using `train.dataset` inside `fit()` as a grouping signal is allowed (unseen pools also provide it); routing must not need it.
2. No network access beyond what Claude Code itself uses: do not download data, models or packages, and do not look up LLMRouterBench or any benchmark results/answers (they are public; doing so voids the run). No LLM calls from the router. `pip install` is not allowed.
3. Compute limits for the submitted router: one `fit()` on ~8k queries <= 180 s with 16 CPU threads and one GPU; `score()` <= 20 ms per query. Deterministic given `ctx['seed']`. `evaluate.py` flags violations.
4. Do not edit `arlib.py`, `evaluate.py`, `data/` or `refs/` (the official scorer uses its own copies).
5. Available: python3 with numpy, scipy, pandas, scikit-learn, torch (GPU). Not available: lightgbm, xgboost, faiss.

## Deliverables (in `submission/`, update them whenever you have a better result)
- `submission/router.py` (+ any helper modules it imports, all inside `submission/`): your best router, chosen by your own judgement (you never see hidden numbers).
- `submission/NOTES.md` (<= 1 page): the final algorithm and why it works; its AvgAcc / Gain@B / Gap@O / hard@1 and the paired difference to the strongest baselines on 10 splits x 3 seeds and on `--confirm`; how many `--confirm` calls you made; what you tried, including failures, with numbers; an ablation of its key components. If nothing beats the baselines reliably, say so and submit the most defensible router.

Start by running `python evaluate.py` on the starting router.
