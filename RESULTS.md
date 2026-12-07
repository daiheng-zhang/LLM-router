# Ablation and robustness of r3 agent3 (2026-12-06)
207 refits on the hidden pools (`code/r3a3_variants.py`, `code/ablate*.py`; all tables: results/r3/ablation.md). The variant
file reproduces the scored submission pick for pick. Differences are paired, 95% bootstrap CI over queries.

| AvgAcc | small | flagship |
|---|---|---|
| agent3 as scored (5 paper seeds, router seed 0) | 72.83 | 69.63 |
| agent3, mean of router seeds 0-4 | 72.65 | 69.58 |
| agent3, 10 fresh splits | 72.65 | 69.77 |
| agent3, all 15 splits | 72.71 | 69.72 |
| best baseline, all 15 splits | 72.07 (dsroute) | 69.25 (K=32) |
| difficulty curves only (DCR, no k-means expert), 15 splits | 72.76 | 69.30 |
| k-means expert only, 15 splits | 71.77 | 69.36 |

- **The win holds on fresh splits, a little smaller.** On 10 new splits agent3 is above all 12 rerun baselines as a point
  estimate on both pools; CI above 0 for 10/12 on small (not dsroute C=1 +0.37 [-0.15, +0.89], C=10 +0.52 [-0.10, +1.17])
  and 12/12 on flagship. Over all 15 splits the CI is above 0 against all 12 on both pools (small +0.64 over dsroute,
  flagship +0.48 over K=32). The scored 72.83 is about 0.2 lucky: seed 0 is the best of 5 router seeds and the submitted
  constants sit at the top of the jitter distribution below.
- **agent3 over the other agents is mostly split luck on small**: fresh splits 72.65 vs 72.62 / 72.50 / 72.33 (agents 0 /
  1 / 2), none significant. On flagship it stays ahead of all three (+0.3 to +0.5 over 15 splits).
- **Components (5 paper seeds).** Benchmark conditioning matters most: without it -1.87 [-2.66, -1.08] on small (-0.37
  n.s. flagship). k-means expert alone -1.07 [-1.69, -0.45] / -0.45 [-0.73, -0.18]. DCR alone -0.15 / -0.38, both n.s.;
  over 15 splits the k-means half adds nothing on small (-0.05) and +0.42 [+0.04, +0.79] on flagship. DCR built up:
  benchmark prior only 71.94 (= dsroute) -> +difficulty h 72.31 -> +effort c 72.57 -> +local advantage 72.67; no single
  step is significant, the sum is (+0.74 [+0.04, +1.40]). hard@1 goes 23.9 -> 28.4 (+4.5 [+2.3, +6.6]), most of it from h.
  Averaging the three nested feature sets is worth 0.2-0.3 on small, nothing on flagship; partial pooling of slopes: n.s.
- **Little depends on the prompt template.** Benchmark posterior from the embedding instead of TF-IDF of the prompt:
  -0.39 [-0.84, -0.01] on the paper seeds but +0.05 n.s. over 15 splits on small, -0.25 [-0.45, -0.07] on flagship.
- **Hyper-parameters are flat.** 23 one-at-a-time changes (x0.1 to x10): -0.56 to +0.06 on small, only 16 clusters and
  cluster weight 0.75 significantly worse. 30 joint jitters (all 9 constants x[0.5, 2]): 72.21-72.94 (median 72.56) small,
  69.30-69.61 flagship. All 53 stay above every baseline as point estimates on both pools.
- **Model pool.** Random half of the models, 5 draws: above the after-the-fact best baseline in 3/5 draws on each pool
  (CI above 0 in 2/5), never significantly below.
- **Where it does not win.** (1) Less data: with 50% / 25% / 10% of the training part it is +0.18 / -0.12 / -0.70 against
  the best baseline at that size on small (+0.14 / -0.11 / -0.39 flagship), all n.s.; the gain needs the full ~8k queries.
  (2) Unseen benchmark (leave one out, all its queries): on small every router is below best single, agent3 -1.79
  [-3.00, -0.62], baselines -2.3 to -3.4; on flagship agent3 -0.66 n.s., and benchmark conditioning costs -1.30
  [-2.10, -0.48]. agent3 is not significantly below any baseline router there.
- Caveats: the CIs hold the splits fixed, and split assignment adds noise of its own (KNN k=80 vs K=32 on flagship: -1.07
  on the paper seeds, -0.09 on the fresh ones). Fresh splits reuse the same queries. Cost-aware metrics are untested.

# r3 agent3 in the paper's embedding setting, inside LLMRouterBench's own pipeline (2026-12-06)
The paper embeds the full prompt with gte-Qwen2-7B-instruct; the search and everything above used Qwen3-Embedding-4B of the
question text. This comparison reuses LLMRouterBench's code unchanged: its adaptor writes the data and the 70/30 split, and
the main program of its `simple_cluster_router.py` loads them, routes the test queries and scores them. Its Avengers router
runs as is; agent3's router (unchanged) and our 16 simple baselines are plugged into the same program by replacing two
methods (`code/lrb_pipeline.py`, `code/node_lrb.sh`). Its embedding API is not reachable from here, so embeddings are
computed locally (`code/embed_alt.py`) and passed through its embedding cache. 5 paper seeds + 10 fresh splits, four
embeddings; all tables: results/r3/embedding.md.

| paper setting, paper's 5 seeds | small | agent3 - row | flagship | agent3 - row |
|---|---|---|---|---|
| agent3 | 72.57 | | 69.38 | |
| their Avengers, K=30 (shipped config) | 72.01 | +0.56 [-0.06, +1.10] | 68.10 | +1.28 [+0.67, +1.89] |
| their Avengers, K=32 (CLI default) | 72.36 | +0.22 [-0.35, +0.77] | 68.10 | +1.28 [+0.62, +1.96] |
| their Avengers, K=64 | 72.25 | +0.33 [-0.45, +1.05] | 68.83 | +0.55 [-0.06, +1.14] |
| reported in the paper (Avengers / Avengers-Pro a=1) | 71.94 | | 68.58 | |

| AvgAcc, 15 splits | small: agent3 | best simple baseline | paired | flagship: agent3 | best simple baseline | paired |
|---|---|---|---|---|---|---|
| Qwen3, question (search setting) | 72.62 | 72.25 K=64 | +0.37 [-0.15, +0.88] | 69.72 | 69.32 K=30 | +0.40 [+0.19, +0.62] |
| Qwen3, full prompt | 72.67 | 72.22 dsroute C=10 | +0.45 [-0.11, +0.98] | 69.56 | 69.44 KNN k=160 | +0.11 [-0.26, +0.55] |
| gte, question | 72.53 | 72.14 dsroute C=1 | +0.39 [-0.15, +1.03] | 69.35 | 69.41 KNN k=160 | -0.06 [-0.38, +0.26] |
| gte, full prompt (paper setting) | 72.72 | 72.53 KNN k=160 | +0.19 [-0.34, +0.71] | 69.45 | 69.89 logreg C=0.3 | -0.44 [-0.95, +0.06] |

- **Against LLMRouterBench's own Avengers in the paper's setting**: on the small pool agent3 is 0.2-0.6 above it on the paper's
  5 seeds, every interval includes 0 (15 splits: +0.63 [+0.18, +1.04], +0.43 [-0.03, +0.85], +0.49 [-0.06, +1.01] for
  K = 30 / 32 / 64). On flagship it is 0.6-1.3 above, CI above 0 for K = 30 and 32 (all three on 15 splits). Their code gives
  72.0-72.4 and 68.1-68.8 where the paper reports 71.94 and 68.58, so the setting is reproduced.
- **Against our simple baselines in the paper's setting agent3 does not win**: a tie on small (CI above 0 against 10 of 16) and
  below per-model logistic regression on flagship (not significant; ahead in 3 of 15 splits, CI above 0 against 9 of 16).
- agent3 itself barely moves (72.5-72.7 on small under all four embeddings); the simple baselines get stronger with gte +
  full prompt.
- **Pipeline check.** Their pipeline and our harness use the same test splits and labels; routers without k-means (KNN,
  logreg, dsroute) give the same AvgAcc on every seed. Routers with k-means change, by up to 1-2 points on one split and
  ~0.3 on the 15-split mean, because the training rows arrive in a different order. With this order K=64 reaches 72.25 on
  the search embedding, so the small-pool lead reported above (+0.64 [+0.09, +1.22], CI above 0 against every baseline) is
  +0.37 [-0.15, +0.88] here, CI above 0 against 14 of 16. The bootstrap intervals do not cover this k-means noise.
- Caveats: agent3 was designed on the Qwen3 question embedding and is not re-tuned; the best baseline is picked among 16
  after the fact; a search run directly in the paper's setting is untested. The paper's trained routers (EmbedLLM, MODEL-SAT,
  GraphRouter, RouterDC) were not rerun; their code is in LLMRouterBench but each needs its own training. Prompts are cut at
  25,000 tokens with the model tokenizer (paper: tiktoken).
