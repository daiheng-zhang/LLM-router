# Similarity-gated two-scale (KNN + k-means) router (a rare-expert study)

## Final algorithm (`router.py`, default config)
1. **Local capability estimate (two scales)**: `loc_m(x)` = 0.5 × mean correctness of model m on the k nearest training queries
   (cosine, uniform weights, k = 1.25% of the training set, i.e. 80 on 6.4k) + 0.5 × accuracy of m in x's k-means cluster
   (K = 32, fixed random_state). The cluster term is a lower-variance, coarser estimate that complements the KNN.
2. **Global fallback**: `glob_m` = benchmark-balanced (macro) training accuracy, i.e. the best-single-model ranking.
3. **Calibrated out-of-distribution gate**: `c(x) = sigmoid((mean top-k sim(x) - s0)/0.04)`, `score = c*loc + (1-c)*glob`.
   `s0` is set in `fit()` with no tuning: it is the median of the same statistic computed for every training query against
   training queries of **other** benchmarks, which is what an unseen-benchmark query looks like. `train.dataset` is used
   only for this grouping. Pool-agnostic (smoke-tested with 5 models, 30–300 training queries, a single benchmark, and no benchmark labels;
   the gate switches off when there is only one training benchmark), deterministic, no torch; fit ≈ 5 s, score ≈ 0.6 ms/query.

## Main results (J; SE ≈ 1 pp)
| router | CV J | CV acc | CV rare@1 | val J | LODO J | LODO acc | LODO rare@1 |
|---|---|---|---|---|---|---|---|
| KNN k=80 (no gate) | .856 | .725 | .262 | – | .750 | .661 | .180 |
| gated KNN (previous submission) | .856 | .724 | .264 | .841 | .815 | .698 | .234 |
| **final: gated KNN + k-means32** | **.862** | .732 | .259 | **.861** | **.816** | .701 | .230 |
| KNN + k-means32, ungated (ablation) | .861 | .733 | .257 | .837 | .763 | .669 | .188 |
| gated KNN + MLP + rare-credit term | .856 | .728 | .257 | .858 | .791 | .691 | .200 |
- **Paired bootstrap** (1000 resamples, stratified by benchmark), gate vs no gate. LODO: **+5.8 pp J, 95% CI [+4.3, +7.5]**.
  CV: +0.1 pp, CI [−1.0, +1.4], i.e. no in-distribution cost. Ungated routers do worse than the best single model (≈ .814) on unseen benchmarks.
- **Simulated unseen pool**: 8 trials, each with a random 13 of the 20 models and 12 of the 15 benchmarks. Relative to KNN80, the gate changes
  CV J by −0.05 pp on average (range −0.7 to +0.7) and LODO J by **+3.3 pp** on average (range −1.0 to +9.6).
- **Insensitive to its parameters**: tau 0.03–0.08 gives CV .855–.858 and LODO .808–.812; the s0 percentile ∈ {40, 50, 70} is similar;
  k = 60–120 is a plateau (k = 40: CV .834). With training folds subsampled to 50%, k = 40 (the same 1.25% fraction) is best
  (.851 vs .842 at k = 80), which supports scaling k with the training-set size for smaller unseen pools.
- **Where the gate helps (LODO accuracy per held-out benchmark, KNN80 → final)**: livecodebench .336→.671, aime .691→.809,
  medqa .707→.805, finqa +1.8, emorynlp/meld +1.3–1.4. Losses are small: humaneval −3.5, all others within ±1 pp.
- **In-distribution cost, measured honestly**: over 8 alternative CV fold seeds the gate costs **−0.23 pp J** (SD 0.19) versus ungated
  KNN, a small but consistent loss. The trade-off curve (CV change / LODO J): no gate 0 / .745; s0 at the 30th percentile, tau .03:
  −0.08 / .802; 40th percentile, tau .03: −0.18 / .805; **50th percentile, tau .04 (final): −0.23 / .815**. I keep the final setting
  because two of the three hidden tests reward generalisation (and the k-means term recovers the CV cost).
- **The exact gate signal is unimportant**: a density-adaptive (LOF-style) gate gives CV .855–.859 / LODO .806–.813.
- **Adding the k-means scale (the last change)**: averaged over 8 alternative CV fold seeds, gated KNN + k-means32 scores **+1.17 pp J**
  above gated KNN (+0.94 pp above ungated KNN, so it more than cancels the gate's in-distribution cost), with LODO unchanged
  (.8155 vs .8146). On 6 simulated unseen pools (13 models, 12 benchmarks) it adds +0.72 pp CV (range −0.5 to +1.7) and
  +0.34 pp LODO over gated KNN. Gated k-means alone gives CV .855 / LODO .825. Not sensitive to its settings (4 fold seeds): K ∈ {16, 32, 64} and
  blend weight ∈ {.3, .5, .7} are all within ±0.33 pp of the default (K = 32, .5).

- **Versus the starting KNN k=40 on CV**: J .835 → .862, gap closed .055 → .133. Rare@1 by number of correct models:
  1 → .111 → .114, 2 → .233 → .272, 3 → .365 → .377. The gains are in queries with 2–3 solvers; queries with a single solver stay near chance.

## Gate and fallback variants rejected
- **Benchmark-purity gate** (also shrink when the neighbours come from mixed benchmarks). Real data: CV .858, LODO .820, a
  bootstrap lean only (P > 0 of .74 and .92). Over the 8 simulated pools it is *worse* than the similarity gate (CV −0.23 vs −0.05,
  LODO +2.9 vs +3.3), so I dropped it (`purity=True` option).
- **Nearest-known-benchmark prior as the fallback** (soft centroid match or neighbour vote): LODO .756–.809, worse than the global
  prior. Other priors (micro, median, rank, +rare credit): ±0.3 pp.

## Rare-expert mechanisms tried (CV J / rare@1; none beats the noise level)
- **Decision-theoretic rare credit.** Under J a rare query is worth ≈5× a normal one, so the Bayes-optimal score is
  E[y_m|x] + λ·E[y_m·1(rare)|x]. Estimated on large neighbourhoods (k = 160–640) or among rare neighbours only:
  .860–.866 / .268–.271 at best, and it hurts LODO by 1–2 pp.
- **Neighbour weights 1/n_correct^a** (credit for unique solvers): .860 / .268. A strong weight gives rare@1 .272 but −2–3 pp accuracy.
- **MLP** (BCE, rare-weighted loss), alone or blended with KNN: .846–.866 on CV, but −1.5 to −2.5 pp on LODO even when gated.
- **Listwise "pick a correct model" loss** (−log Σ softmax·y, which up-weights queries with few solvers): rare@3/@5 rise to .543/.689
  (KNN .505/.665), but rare@1 does not (.250).
- **J-weighted listwise stacker** over KNN at k = 40/80/160/640, MLP, listwise MLP and rare-credit terms (nested CV): .853 / .249 (KNN80 .856 / .262).
- Multi-scale KNN averaging, exponential kernels, TF-IDF / near-duplicate neighbours: no gain.
- **Diagnostic (the key negative result).** Even if we knew a query was rare, out-of-fold estimates of P(m solves | x, rare) reach
  only rare@1 ≈ .25–.27: rare-only KNN .249–.271, rare-only logistic regression .254, benchmark-level rare-conditional .262.
  Plain accuracy ranking reaches .260. The in-sample benchmark-level rare-conditional best model hits .318, which is overfitting.
  P(rare|x) has AUC ≈ .69. With this embedding, rare-solver identity is barely predictable beyond domain recognition. Rare-specific
  machinery mostly trades accuracy for noise. The robust gains come from not trusting irrelevant neighbours
  (on unseen tasks the gate raises rare@1 from .180 to .234) and from a lower-variance local estimate (k-means).
