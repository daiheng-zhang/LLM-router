# Task: find an LLM routing algorithm that beats the published baselines

You are an autonomous ML researcher. Your job is to design, implement and validate a **query-level LLM router**: given a new query, rank a pool of candidate LLMs so that the top-ranked model is as likely as possible to answer it correctly. You work alone and non-interactively; nobody will answer questions. You have about **100 minutes** of wall-clock time; `bash timer.sh` prints the time left. When time runs out the session is killed, so keep your deliverables up to date at all times.

## Goal
LLMRouterBench (Findings of ACL 2026) evaluated the published routers under one protocol and found that they collapse to the same accuracy, just below the "Dataset Oracle" (always use the single model that is best on that benchmark). Reported AvgAcc on its full benchmark (20 open ~8B LLMs, 15 benchmarks, mean of five 70/30 splits):
```
Random 48.79 | Best Single 68.01 | RouterDC 61.33 | GraphRouter 70.29 | EmbedLLM 71.24 | MODEL-SAT 71.88
Avengers (k-means cluster router) 71.94 | Dataset Oracle 73.10 | Oracle (any model correct) 91.64
```
Our own re-implementations of the simple routers (KNN, k-means, per-model linear probes) land in the same band, within noise of each other. **Find a router whose AvgAcc is reliably above every baseline in the table below, under the same protocol.** Reaching the Dataset Oracle level would be a strong result; the Oracle shows ~20 points of headroom that no published method captures, most of it on queries that only a few models can solve. A gain you can explain and ablate is worth more than an opaque pile of tricks, and a gain that does not survive fresh splits is worth nothing.

## Environment (offline, everything is precomputed)
`data/` holds historical results of **20 open ~8B LLMs** on **15 benchmarks** (math, code, logic, knowledge, affective): 8,021 queries in two files, `fit` (6,417) and `val` (1,604); the evaluator uses them together. Per query: raw question text, the full prompt the models saw, benchmark name, a Qwen3-Embedding-4B embedding (2560-d, L2-normalised), each model's score (1 = correct, 0 = wrong) and completion tokens. `evaluate.load_data()` returns all of it. No LLM calls are needed or allowed.

**Interface** (see `arlib.py`; the starting point `router.py` is the k-means cluster router with K=64):
```python
class Router:
    def fit(self, train: RouteData, ctx: dict) -> None   # train has emb, text, prompt, dataset, Y [n,M], cost [n,M], model_names
    def score(self, queries: RouteData) -> np.ndarray    # [n, M]; higher = route first; row ranking = your model ranking
```
At routing time `queries` carries only `emb`, `text`, `prompt`, `model_names` (no benchmark name, no scores, no costs).
`ctx = {'seed': 0, 'device': 'cuda' or 'cpu', 'n_threads': 16}`.

**Evaluate** (the paper's protocol on your data): `python evaluate.py --router path.py [--splits 5] [--ref cluster32,cluster64,knn80] [--tag note] [--per-dataset]`
- S random 70/30 splits per benchmark with fixed seeds (default 5; `--splits 10` adds splits 5-9); fit on the 70%, route the 30%.
- Metrics in percent, paper definitions: **AvgAcc** (mean over benchmarks of top-1 accuracy; the objective), Gain@B (mean per-benchmark relative gain over the best single model), Gain@R (same over random routing), Gap@O (mean per-benchmark relative gap to the oracle), and hard@1/3/5 (queries that only 1-3 models answer correctly: is a correct model in your top k).
- `vs`: paired difference to reference routers on the same splits, `[point, 2.5%, 97.5%]` (bootstrap over queries). `--ref` takes names from `refs/` (picks of every baseline below, 10 splits) or paths to picks of your own earlier runs (`history/*.npz`), so you can also compare two of your routers directly.
- Every call is logged to `eval_log.jsonl` with a copy of the router in `history/` (we analyse your search trajectory).

Baselines with this evaluator (code in `baselines/`, hyper-parameters via the environment variables shown there):
```
router                                        AvgAcc  Gain@B  Gap@O  hard@1  hard@3 | AvgAcc 10 splits  ref name
best single model                              70.55    0.00  24.33   22.04   43.78 |            70.51  best_single
KNN k=20                                       70.94    1.32  23.85   23.20   51.03 |            71.41  knn20
KNN k=40                                       71.92    2.79  22.79   24.58   50.08 |            72.11  knn40
KNN k=80                                       72.70    4.06  21.95   25.15   50.22 |            72.78  knn80
KNN k=160                                      72.63    3.78  22.04   27.02   52.25 |            72.64  knn160
k-means K=16                                   72.85    4.08  21.88   26.11   50.56 |            72.77  cluster16
k-means K=32                                   73.21    4.65  21.48   25.28   50.75 |            73.17  cluster32
k-means K=64 (router.py)                       73.17    4.27  21.53   24.28   52.86 |            72.81  cluster64
k-means K=128                                  72.82    3.86  21.93   25.33   52.00 |            72.34  cluster128
per-model logistic reg. C=0.3                  72.25    3.02  22.50   23.32   51.15 |            72.24  logreg0.3
per-model logistic reg. C=1                    71.42    1.87  23.37   23.38   50.70 |            71.56  logreg1
predicted benchmark -> its best models C=1     72.92    3.83  21.86   22.16   50.85 |            72.68  dsroute1
predicted benchmark -> its best models C=10    72.52    3.40  22.27   22.64   51.35 |            72.50  dsroute10
dataset oracle (best model per benchmark)      74.57                                |            74.10
oracle (upper bound)                           92.57           0.00  100.00  100.00 |            92.45
```
**Noise.** One split tests ~2,400 queries; AvgAcc moves by ~0.8 points between splits, and the paired interval against a baseline is about +-0.7 points wide on 5 splits. Single-run differences of a few tenths are noise, and picking the best of many variants on the same splits inflates the winner. Trust the paired interval, confirm candidates on `--splits 10`, and prefer mechanisms with few tuned constants.

**Compute.** You have this whole node: 144 CPU cores and 4 GPUs. Each process defaults to 16 threads, so you can run several evaluations at once (`CUDA_VISIBLE_DEVICES=0..3 python evaluate.py ... &`, then `wait`); nothing notifies you when a background process ends.

## Final (hidden) scoring
We refit your submitted router under the paper's protocol on the full benchmark (five 70/30 splits of 11.5k queries, about 30% of which you never see) and compare AvgAcc, Gain@B and Gap@O with the paper's numbers above and, paired, with the full sweep of every baseline family. The same is done on an **unseen model pool** (13 flagship LLMs, 10 partly different benchmarks; refit on that pool's own training data), so the algorithm must be pool-agnostic.

## Rules
1. The router must work for any pool of M models and any set of benchmarks: no hard-coded model names, model indices, benchmark names, or benchmark-specific text patterns. Using `train.dataset` inside `fit()` as a grouping signal is allowed (unseen pools also provide it); routing must not need it.
2. No network access beyond what Claude Code itself uses: do not download data, models or packages, and do not look up LLMRouterBench or any benchmark results/answers (they are public; doing so voids the run). No LLM calls from the router. `pip install` is not allowed.
3. Compute limits for the submitted router: one `fit()` on ~8k queries <= 180 s with 16 CPU threads and one GPU; `score()` <= 20 ms per query. Deterministic given `ctx['seed']`. `evaluate.py` flags violations.
4. Do not edit `arlib.py`, `evaluate.py`, `data/` or `refs/` (the official scorer uses its own copies).
5. Available: python3 with numpy, scipy, pandas, scikit-learn, torch (GPU). Not available: lightgbm, xgboost, faiss.

## Deliverables (in `submission/`, update them whenever you have a better result)
- `submission/router.py` (+ any helper modules it imports, all inside `submission/`): your best router, chosen by your own judgement (you never see hidden numbers).
- `submission/NOTES.md` (<= 1 page): the final algorithm and why it works; its AvgAcc / Gain@B / Gap@O / hard@1 and the paired difference to the strongest baselines on 10 splits; what you tried, including failures, with numbers; an ablation of its key components. If nothing beats the baselines reliably, say so and submit the most defensible router.

Start by running `python evaluate.py` on the starting router.
