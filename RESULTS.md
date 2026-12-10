# Run r4 (2026-12-06): four agents search for a router in the paper's setting

Setup: [README.md](README.md). Four nodes, one Opus 5.5 agent each, 100-minute budget (they stopped after 45-75 min;
API-list cost $269). Audit clean: no network calls, no hard-coded model or benchmark names, scorer files untouched.
`--confirm` calls: 2 / 3 / 2 / 2. All four `NOTES.md` say "no reliable win over KNN k=160".

## Routers (`results/r4/agent*/submission/`)
| agent | method | gradient training |
|---|---|---|
| agent0 | LGK: KNN (k=80) shrunk toward the model's accuracy on the query's benchmark, averaged with kernel ridge regression | no (closed form) |
| agent1 | mean of 10 small MLPs, averaged with KNN over k = 80 / 160 / 320 | yes |
| agent2 | KNN k=160 + 4 MLPs + KNN k=160 in a 128-d metric trained with a listwise routing loss | yes |
| agent3 | SKR-L: softmax similarity kernel + shrinkage toward benchmark accuracy + prompt-length term | no (3 constants) |

All four are smoothed neighbourhood averages on the paper's embedding. One fit takes seconds.

## Final scoring inside LLMRouterBench's pipeline (`results/r4/compare.md`)
AvgAcc in %, mean of 3 router seeds. Small pool = 20 models x 15 benchmarks. Flagship pool = 13 models x 10 benchmarks,
never shown to the agents. Differences are paired, with a 95% bootstrap interval over queries and router seeds; `*` = the
interval excludes 0. `prev_agent` is the router of an earlier search, which the agents had in their baseline table.

| router | small: paper's 5 seeds | 10 fresh | all 15 | vs prev_agent, 10 fresh | vs KNN k=160, 10 fresh | flagship, all 15 | vs logreg C=0.3, all 15 |
|---|---|---|---|---|---|---|---|
| agent0 | 72.78 | 72.96 | 72.90 | +0.22 [-0.29, +0.70] | +0.33 [-0.14, +0.86] | 69.73 | -0.17 [-0.59, +0.25] |
| agent1 | 72.97 | 73.06 | 73.03 | +0.31 [-0.23, +0.81] | +0.43 [+0.06, +0.84]* | 69.59 | -0.30 [-0.73, +0.15] |
| agent2 | 72.86 | 73.21 | 73.10 | +0.47 [-0.01, +0.95] | +0.58 [+0.23, +1.01]* | 69.63 | -0.26 [-0.67, +0.15] |
| agent3 | 72.95 | 73.18 | 73.11 | +0.44 [-0.04, +0.93] | +0.55 [+0.07, +1.08]* | 69.32 | -0.57 [-1.08, -0.03]* |
| prev_agent | 72.53 | 72.75 | 72.67 | | | 69.46 | |
| KNN k=160 | 72.33 | 72.63 | 72.53 | | | 69.20 | |
| logistic regression, C=1 (small) / C=0.3 (flagship) | 72.35 | 72.46 | 72.42 | | | 69.89 | |
| LLMRouterBench Avengers, K=30 / 32 / 64 (their code) | 72.01 / 72.18 / 71.99 | 72.23 / 72.19 / 72.34 | 72.15 / 72.19 / 72.23 | | | 68.31 / 68.31 / 68.81 | |
| paper: Avengers / MODEL-SAT / EmbedLLM / GraphRouter | 71.94 / 71.88 / 71.24 / 70.29 | | | | | Avengers-Pro 68.58 (5 seeds) | |
| paper: Dataset Oracle | 73.10 | | | | | 69.16 (5 seeds) | |

- **Verdict under the criterion fixed before the search: no win, for all four.** The criterion asks for an interval above 0
  against the best baseline, picked after the fact, on the 10 fresh splits of the small pool and on the flagship pool. On
  the small pool the best baseline is `prev_agent`, and no interval against it excludes 0. On the flagship pool plain
  per-model logistic regression stays on top, and agent3 is significantly below it.
- **Small pool: a small real gain over the simple baselines and over LLMRouterBench's Avengers.** On all 15 splits agents
  1-3 are +0.50 to +0.58 above KNN k=160 and all four are +0.7 to +0.95 above the Avengers for every K (intervals above 0).
  On the paper's 5 seeds alone they score 72.8-73.0 against 72.0-72.2 for our rerun of the Avengers (the paper reports
  71.94); that difference is significant for agents 1-3 for every K. Against the best simple baseline on those 5 seeds
  (logreg C=1, +0.4 to +0.6) no interval excludes 0.
- **Weakest point of that gain**: only the seed-42 test queries were never shown to the agents. The other splits re-draw
  from queries they developed on (the router is refitted, the design is not). On seed 42 the agents score 72.29 / 71.65 /
  71.64 / 72.36, against 72.14 for `prev_agent` and 71.69 for the best simple baseline; every interval against these two includes 0.
- **Flagship pool**: all four are above the Avengers (+0.5 to +1.4, intervals above 0) and agents 0-2 are above KNN k=160
  (+0.4 to +0.5, intervals above 0), but nothing beats logreg C=0.3 (69.89).
- **Where the limit seems to be** (agent1's measurement): for near-duplicate queries the per-model residuals, after removing
  the benchmark effect, correlate only 0.20. Most of the 18 points between Dataset Oracle and Oracle is per-query
  randomness that the embedding cannot predict. By the agents' own ablations their gains come from averaging estimators
  and from benchmarks with sub-tasks (bbh, korbench), not from a new per-query signal.
- The agents' own `--confirm` estimates against KNN k=160 (-0.11 / +0.15 / +0.41 / +0.29) rank the four routers the way
  the hidden scoring does.
- Not run: the paper's trained routers (EmbedLLM, MODEL-SAT, GraphRouter, RouterDC). Their numbers are the paper's.

## Against the paper's "Performance metrics on LLMRouterBench" figure
![four metrics next to the paper's figure](results/r4/paper_figure.png)

arXiv 2601.07206v1, Fig. 4; small pool, the paper's 5 seeds, the figure's own arithmetic (`code/lrb_figure.py`, table in
`results/r4/paper_figure.md`). Our rerun of their Avengers lands on the figure's bar, and so does the recomputed Dataset
Oracle (73.10 / 69.25 / 8.30 / 20.71).

| | AvgAcc | Gain@R | Gain@B | Gap@O |
|---|---|---|---|---|
| paper: RouterDC† | 61.33 | 46.6 | -8.8 | 33.3 |
| paper: GraphRouter† | 70.29 | 63.6 | 3.9 | 23.7 |
| paper: EmbedLLM† | 71.24 | 66.2 | 5.4 | 22.8 |
| paper: MODEL-SAT† | 71.88 | 64.4 | 6.5 | 22.1 |
| paper: Avengers | 71.94 | 64.6 | 6.7 | 22.0 |
| Avengers, their code rerun (K=30) | 72.01 | 64.58 | 6.72 | 21.92 |
| KNN k=160 | 72.33 | 65.88 | 7.25 | 21.54 |
| logistic regression C=1 | 72.35 | 65.27 | 7.33 | 21.52 |
| prev_agent | 72.53 | 65.97 | 7.57 | 21.35 |
| agent0 | 72.78 | 66.62 | 7.97 | 21.05 |
| agent1 | 72.97 | 67.52 | 8.24 | 20.84 |
| agent2 | 72.86 | 67.23 | 7.96 | 20.98 |
| agent3 | 72.95 | 67.27 | 8.20 | 20.84 |
| paper: Dataset Oracle | 73.10 | 69.3 | 8.3 | 20.7 |

† = the paper reports the peak score on the test set. The four agents are above every router of the figure on all four
metrics and just under the Dataset Oracle. So are the simple baselines: KNN k=160 and logistic regression already beat
the figure's routers, and the agents add 0.4-0.6 AvgAcc on top. Gain@R is dominated by AIME (Random 15.56, about 18
test questions per split). The ratio metrics have no intervals.

# Generalisation experiments (2026-12-09)

Setup: [README.md](README.md#generalisation-experiments-2026-12-09). RNCA+ is the router of `results/r4/agent2`
(`code/ablation_a2.py`), RNCA its learned metric used alone. Nothing was tuned for these runs. Full tables with every
run and interval: [results/extra/compare.md](results/extra/compare.md).

## Accuracy: three pools x four embedding models
AvgAcc in % over 15 splits (three router seeds for the seeded routers). KNN = k 160. LR = logistic regression with the
best of C = 0.3 / 1 / 3 on the test splits. `*` = the paired 95% interval of the difference to KNN excludes 0.

| pool | embedding | best single | LR | KNN | RNCA | RNCA+ | RNCA - KNN | RNCA+ - KNN |
|---|---|---|---|---|---|---|---|---|
| small | all-MiniLM-L6-v2 (22M) | 68.79 | 71.51 | 71.29 | 72.86 | 72.73 | +1.57 [+0.95, +2.20]* | +1.44 [+0.82, +2.01]* |
| small | bge-large-en-v1.5 (335M) | 68.79 | 71.59 | 70.83 | 72.39 | 72.25 | +1.56 [+0.79, +2.28]* | +1.42 [+0.71, +2.12]* |
| small | gte-Qwen2-1.5B-instruct | 68.79 | 71.62 | 71.93 | 72.36 | 72.34 | +0.42 [-0.19, +1.02] | +0.40 [-0.09, +0.93] |
| small | gte-Qwen2-7B-instruct | 68.79 | 72.41 | 72.45 | 72.97 | 73.04 | +0.52 [+0.06, +1.05]* | +0.59 [+0.19, +1.06]* |
| flagship | all-MiniLM-L6-v2 (22M) | 65.71 | 68.33 | 69.31 | 69.00 | 69.23 | -0.31 [-0.68, +0.04] | -0.08 [-0.39, +0.23] |
| flagship | bge-large-en-v1.5 (335M) | 65.71 | 68.70 | 69.11 | 69.06 | 69.23 | -0.05 [-0.55, +0.46] | +0.12 [-0.32, +0.57] |
| flagship | gte-Qwen2-1.5B-instruct | 65.71 | 69.45 | 69.42 | 69.49 | 69.68 | +0.07 [-0.38, +0.52] | +0.26 [-0.12, +0.64] |
| flagship | gte-Qwen2-7B-instruct | 65.71 | 69.93 | 69.11 | 69.52 | 69.62 | +0.40 [+0.05, +0.74]* | +0.51 [+0.18, +0.81]* |
| routerbench | all-MiniLM-L6-v2 (22M) | 79.70 | 79.51 | 79.83 | 79.73 | 79.85 | -0.10 [-0.29, +0.08] | +0.02 [-0.12, +0.19] |
| routerbench | bge-large-en-v1.5 (335M) | 79.70 | 79.80 | 79.74 | 79.65 | 79.75 | -0.09 [-0.35, +0.15] | +0.01 [-0.18, +0.20] |
| routerbench | gte-Qwen2-1.5B-instruct | 79.70 | 79.60 | 79.78 | 79.82 | 79.80 | +0.04 [-0.18, +0.31] | +0.02 [-0.18, +0.25] |
| routerbench | gte-Qwen2-7B-instruct | 79.70 | 79.64 | 79.73 | 79.78 | 79.84 | +0.05 [-0.22, +0.34] | +0.11 [-0.13, +0.38] |

- **Small pool**: the learned metric is above KNN under all four embeddings, significantly under three, and by more
  when the embedding is small. With the 22M MiniLM, RNCA reaches 72.86, against 72.97 with the 7B model.
- **Flagship pool**: no gain over KNN under the three other embeddings. The gain measured before belongs to the 7B
  embedding. The lead of logistic regression there does too: under MiniLM and bge-large it is below KNN and
  significantly below RNCA+.
- **RouterBench**: gpt-4-1106-preview is the best model on six of the seven benchmarks (Dataset Oracle 79.78 against
  79.70), and the best setting of every router is within 0.15 points of it (7B embedding: RNCA+ +0.14
  [-0.06, +0.34], the benchmark classifier +0.06 [+0.01, +0.12]*).
- Over the 12 combinations RNCA+ is significantly above KNN in 4 and never significantly below KNN or the best
  logistic regression.

## Performance-cost setting on RouterBench
7B embedding, 15 splits, alpha from 0 to 1 in steps of 0.01, RouterBench's released dollar costs
(`code/node_cost_extra.sh`, `code/lrb_cost_compare.py`; full report with the 5-split and 10-split views in
[results/extra/cost_routerbench.md](results/extra/cost_routerbench.md)). Best single model: gpt-4-1106-preview, AvgAcc
79.70 at $33.99 per test split. PerfGain and CostSave are LLMRouterBench's definitions (best configuration on the test
split). CostSave exists only when some configuration reaches the accuracy of the best single model; "draws" is the
share of bootstrap draws in which one does, and the interval is taken over those draws.

| router | AvgAcc at alpha=1 | cost at alpha=1 | PerfGain % | CostSave % | draws |
|---|---|---|---|---|---|
| Avengers-Pro, their code, K=64, top_k=1 | 79.38 | $29.4 | -0.40 [-0.77, -0.08]* | n/a | n/a |
| Avengers-Pro, their code, K=64, top_k=3 | 79.61 | $28.7 | -0.11 [-0.31, +0.10] | n/a | n/a |
| cluster router K=64 | 79.69 | $29.0 | -0.01 [-0.32, +0.26] | n/a | n/a |
| benchmark classifier | 79.77 | $28.9 | +0.10 [+0.03, +0.31]* | +16.82 [+16.32, +19.42]* | 100% |
| logistic regression C=0.3 | 79.64 | $25.6 | -0.08 [-0.38, +0.23] | n/a | n/a |
| KNN k=160 | 79.73 | $26.8 | +0.04 [-0.33, +0.42] | +21.19 [+20.92, +31.93]* | 57% |
| RNCA, BCE loss | 79.64 | $25.0 | -0.07 [-0.45, +0.21] | n/a | n/a |
| RNCA | 79.78 | $24.7 | +0.10 [-0.16, +0.40] | +28.38 [+27.16, +35.07]* | 76% |
| RNCA+ | 79.84 | $24.6 | +0.17 [-0.07, +0.44] | +31.03 [+27.77, +37.18]* | 92% |

- The other routers of the table match gpt-4-1106-preview to within 0.15 points while spending $24.6 to $29.0 instead of
  $34.0. The accuracy threshold of CostSave falls inside that band, so the metric is all-or-nothing here: logistic
  regression and the cluster router end 0.06 and 0.01 points short of it and get no CostSave (the report gives no share
  of draws for a router whose point estimate is undefined).
- Avengers-Pro (LLMRouterBench's code) ends 0.32 points below gpt-4-1106-preview with top_k=1 and 0.09 below with
  top_k=3, so it has no CostSave either. Paired PerfGain, RNCA+ minus Avengers-Pro: +0.58 [+0.24, +0.99]* (top_k=1),
  +0.29 [+0.02, +0.56]* (top_k=3). Its offline accuracy and cost agree with its own `evaluate_routing()` in all 360
  checks.
- RNCA+ reaches the threshold at 31.0% lower cost, in 92% of the draws. Paired with KNN k=160 the CostSave difference
  is +9.84 points [+1.65, +11.92] over the 56% of draws in which both are defined.
- PerfGain lies between -0.40% and +0.17%; only the intervals of the benchmark classifier (+0.10) and of Avengers-Pro
  with top_k=1 (-0.40) exclude 0.

## ParetoDist among the routers that were rerun
`LRB_PARETO_SET` in `code/lrb_cost_compare.py`: S = the single models of the pool and the 101 configurations of each
listed router; cost and AvgAcc min-max normalised over S; ParetoDist = mean L1 distance of a router's configurations to
the nearest frontier point. Frontier and normalisation are recomputed in every bootstrap draw. LLMRouterBench does not
state its normalisation and the value depends on S, so these numbers are comparable only with each other. Values
below are multiplied by 100; "frontier" is the number of distinct frontier points that belong to the router.

| pool, splits (frontier points) | router | ParetoDist x 100 | frontier | RNCA+ - row |
|---|---|---|---|---|
| flagship, 5 (90) | Avengers-Pro, their code, K=64 | 2.35 [1.26, 3.70] | 20 | -1.73 [-3.00, -0.31]* |
| | KNN k=160 | 2.37 [1.55, 3.56] | 4 | -1.74 [-2.52, -0.64]* |
| | RNCA+ | 0.63 [0.29, 1.55] | 67 | |
| flagship, 15 (105) | Avengers-Pro, their code, K=64 | 2.22 [1.31, 3.36] | 24 | -1.83 [-2.92, -0.70]* |
| | KNN k=160 | 2.09 [1.42, 3.18] | 6 | -1.70 [-2.46, -0.86]* |
| | RNCA+ | 0.39 [0.14, 1.32] | 76 | |
| routerbench, 15 (129) | Avengers-Pro, their code, K=64 | 1.29 [0.83, 1.57] | 19 | -1.22 [-1.50, -0.66]* |
| | KNN k=160 | 0.77 [0.49, 1.05] | 15 | -0.70 [-0.93, -0.34]* |
| | RNCA | 1.13 [0.94, 1.35] | 14 | -1.06 [-1.23, -0.80]* |
| | RNCA+ | 0.07 [0.03, 0.27] | 84 | |

- RNCA+ is significantly closer to the frontier than KNN and Avengers-Pro on both pools.
- On RouterBench RNCA alone is farther from the frontier than KNN (+0.36 [+0.04, +0.74]*).
- `results/extra/compare.md` now lists Gain@R for RouterBench, against the expected accuracy of a uniformly random
  choice (the Random Router of the benchmark is one sampled model per query).
