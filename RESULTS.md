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
