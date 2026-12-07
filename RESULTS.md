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
