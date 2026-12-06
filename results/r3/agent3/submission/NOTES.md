# Difficulty-Conditioned Router (DCR) + cluster expert

## Algorithm (`router.py`; fit ~26 s, score 0.3 ms/query, deterministic, no model or benchmark identities)
1. **Benchmark posterior** P(d|x): TF-IDF (1-2 grams) of the prompt -> multinomial LR fit on `train.dataset` (99.3 % accurate; soft for aime/math500, which share a template).
2. **Difficulty** h(x) = logit of the mean correctness *over all M models* on the 80 nearest training queries (embedding cosine).
   **Effort** c(x) = their mean log completion tokens. **Local advantage** adv_j(x) = model j's smoothed neighbour logit-accuracy (k=20) minus its mean over models.
3. **Per-(benchmark, model) curves** p_j(x|d) = sigmoid(a_dj + b_dj h + g_dj c + s_d adv_j). The slopes are a shared per-model slope plus an L2-penalised
   per-benchmark deviation, fit jointly by L-BFGS on leave-one-out features. DCR_j = sum_d P(d|x) p_j(x|d), averaged over the feature sets {h}, {h,c}, {h,c,adv}.
4. **Score = 0.5·DCR + 0.5·cluster expert**, where the cluster expert is the k-means (K=32) cell accuracy averaged over 4 partitions (seeds).

**Why.** Within a benchmark, models degrade at different rates as queries get harder, so the best model changes along a difficulty axis.
That axis is estimated with low variance by pooling all M models' outcomes on the neighbours. kNN and cluster routers instead take the argmax
of M separate noisy cell accuracies. The cluster expert restores model-specific topical strengths, which a 1-d curve cannot express.
Plugging in the *true* per-query difficulty gives no gain over the estimate (72.85 vs 72.80, dev), so this mechanism is saturated.

## Results (official evaluator, 10 splits; final file = tag `final_bagged_km4`)
AvgAcc **73.67**, Gain@B **5.37**, Gap@O **20.90**, hard@1 **27.62** (cluster32 73.17, dataset oracle 74.10). On 5 splits: 73.97 / 5.85 / 20.66 / 27.70.
Paired dAvgAcc [95 % CI]:
- cluster32 +0.50 [−0.11, 1.12]
- cluster64 +0.85 [0.20, 1.51]
- cluster16 +0.90 [0.16, 1.66]
- knn80 +0.88 [−0.05, 1.65]
- knn160 +1.03 [0.01, 1.92]
- dsroute1 +0.98 [0.27, 1.69]
- logreg0.3 +1.42 [0.59, 2.20]

dHard@1: +3.25 [1.71, 4.88] vs cluster32, and significant against all baselines except knn160.
**Seed caveat:** the cluster32 reference is a lucky k-means seed. With seeds 1/2/3 it gets 72.45/73.02/72.76 (mean of 4 seeds 72.85).
Against those runs the router gets +1.22 [0.53, 1.94], +0.65 [0.00, 1.41] and +0.91 [0.28, 1.54].
A single-partition version scored 73.73/73.41/73.63/73.69 over seeds 0-3, including +0.56 [0.03, 1.09] vs cluster32 at seed 0.
I submit the 4-partition average because it has the same mean and a smaller seed spread (73.67/73.54/73.71).
**Split halves:**
- splits 0-4: cluster32 +0.76 [−0.02, 1.49], knn80 +1.27 [0.16, 2.34], dsroute1 +1.05
- splits 5-9: cluster32 +0.24 [−0.45, 0.92], cluster64 +0.91 [0.06, 1.78], logreg0.3 +1.13

The gain is positive in every half against every baseline; it is not always significant against cluster32 and knn80.
**Development splits** (seeds 9000-9019, disjoint; design choices were made there): +0.90 / +0.88 vs cluster32.
**Honest verdict:** the router is reliably above the kNN, logistic and predicted-benchmark families and most cluster settings. Against the best cluster
setting the expected gain is about +0.5 to +0.8, but a 10-split interval excludes 0 only for some k-means seeds.
**Other pools:** on 12 random sub-pools (13 of 20 models × 10 of 15 benchmarks), the blend gets +0.14 ± 0.10 vs cluster32 (6/12 wins).
Pure DCR gets −0.11 ± 0.22 there, which is why the cluster expert is in the final router. Expect a smaller gain on the unseen pool.

## Ablation (official 10 splits)
- Benchmark prior P(d|x)·acc_d: 72.74.
- Add the difficulty curves h: 73.15. These give most of the hard@1 gain (+4.7).
- Add effort c: 73.19. Add adv: 73.20.
- Average of the 3 feature sets: 73.48 (+0.3 over each single set, consistent on all split families).
- Add the cluster expert: 73.73 (single partition) or 73.67 (4 partitions).

Variants:
- h-only DCR + cluster: 73.42.
- Cluster expert with K=16: 73.47. With K=64: 73.71.
- Embedding-LR posterior instead of TF-IDF: 73.30 (without the cluster expert).
- Blend weights 0.2/0.3/0.5 differ by ≤0.3 on all split families.

## Tried and failed (dev splits; h-only DCR = 72.80, cluster64 = 72.05, knn80 = 71.48)
- Within-benchmark kNN with Beta shrinkage: 71.2-71.7.
- Global kNN shrunk to the benchmark prior: 72.2.
- Ridge/BLUP stacking of multi-scale kNN residuals across models: 71.0-71.8.
- 2-5 latent difficulty dimensions: 72.2-72.4.
- Ridge-predicted difficulty: 71.9-72.4.
- Hierarchical/low-rank intercepts: 72.5-72.8.
- Quadratic curves: 72.8.
- Same-benchmark neighbours: −0.5.
- Linear-probe advantage feature: ±0.1.
- Multi-task MLP: 70.4.
- Bagging the curves: −0.1 to −0.4.
- TF-IDF text neighbours: −0.7 to −1.0.
- Cluster accuracy as a learned feature instead of the blend: no better.
- Restricting the choice to the predicted benchmark's top-T models: ±0.1.
- Multi-K cluster ensembles or adding kNN to the blend: no better.
- Second-stage mechanisms, gain over cluster32 on official / dev1 / dev2 (final router: +0.50 / +0.87 / +0.96). None is better:
  - Combining DCR and clusters:
    - residual boosting (τ=0/50): AvgAcc 73.19-73.33 / 72.60-72.68 / 74.04, all below the final router's 73.67 / 72.82 / 74.35.
    - logit sum: +0.56 / +0.82 / +0.92. Rank sum: +0.38 / +0.97 / +0.92.
  - Different second experts:
    - within-benchmark k-means: +0.16 / +1.09 / +0.64.
    - prompt-template TF-IDF k-means: +0.13 / +1.06 / +0.52.
    - supervised-metric kNN: +0.16 / +0.59 / +0.14.
  - Changes to the curve features:
    - model-specific token-effort feature: AvgAcc unchanged within 0.1.
    - cell-level instead of kNN difficulty: +0.47 / +0.82 / +0.96.
  - Model-graph smoothing of scores (λ=0.2/0.4): +0.51-0.52 / +0.89-0.96 / +0.94-1.00.
  - Decision-relevant fitting on informative queries only (0 < #correct < M; the exact argmax criterion): identical within 0.04.
  - Per-benchmark router choice: even with test-set hindsight it adds only +0.4 to +0.7, so a realistic selector would not pay off.

## Robustness checks
- Smoke test passes: missing costs (`cost=None`), a benchmark with only 2 training queries, a 7-model pool and seed 3. Scores are finite and
  identical across refits.
- Fit on about 12k queries (larger than the hidden set) takes about 10 s single-process; in the parallel evaluator runs it took 26 s.
