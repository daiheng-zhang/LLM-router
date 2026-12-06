# Rare-expert router: utility-targeted, difficulty-conditioned, shrunk KNN with a novelty gate

## Algorithm (`router.py`, numpy only, fit ≈1 s, score ≈2 ms/query, deterministic, pool-agnostic)
1. **Route on J's own utility.** Per training query i and model m: `UA_im = y_im·N/(B·n_bench(i))`
   (avg_acc is a macro mean) and `UR_im = c_im·1[1–3 models correct]`. Rank by `UA + b·UR` with
   `b = 0.5·N/N_rare`, the exact exchange rate between J's two terms (derived, not tuned). So the router
   estimates `P(m correct|x) + b·P(m correct ∧ few others correct|x)`, which favours models that are right
   *when the consensus is wrong*.
2. **Hierarchical shrinkage.** KNN means (k=80 for UA, k=160 for UR) are shrunk toward a soft benchmark prior
   `Σ_d P(d|x)·mean_d(U)`, with pseudo-counts 80/100 and P(d|x) from 20-NN votes. Benchmark names are used only in fit.
3. **Difficulty-conditioned benchmark statistics (main rare-expert mechanism).** Predicted difficulty h(x) = mean
   fraction of models correct over 40 NN (leave-self-out for training queries, so the noise matches). A second
   estimate averages U over training queries of the soft-predicted benchmark with a Gaussian kernel (bw=0.05) on
   |h(x)−h_j|: *in this benchmark, on queries about this hard, who wins?* A 1-D conditioning variable gives much
   lower variance than estimating P(m ∧ rare) from ~20 rare neighbours in 2560-d. Local score = 0.2·(2) + 0.8·(3).
4. **Novelty gate.** ref_d = 5th percentile of the leave-self-out mean top-20 similarity per benchmark. If a query's
   mean top-20 similarity < `Σ P(d|x)·ref_d − 0.05`, a sigmoid (τ=0.01) blends toward the global macro-averaged
   utility, which is close to the best single model. Without it, every KNN-type router was *below best-single* on LODO.

## Results
| official evaluator | CV J | avg_acc | rare@1 | rare@3 | val J | LODO J | LODO rare@1 |
|---|---|---|---|---|---|---|---|
| KNN k=40 (start) / best baseline (k-means) | 0.835 / 0.862 | 0.715 / 0.733 | 0.240 / 0.26 | 0.512 | – | 0.745 | 0.168 |
| best single model | 0.814 | 0.703 | 0.222 | 0.439 | | 0.814 | 0.222 |
| **final** | **0.878** | 0.730 | **0.296** | 0.552 | 0.841 | **0.828** | **0.238** |

Simulated unseen pools (random 13-model subsets, 2 draws): CV J KNN40 0.880/0.908 vs final 0.919/0.937.
LODO on the same pools (unseen pool + task): final 0.860/0.887, best single 0.845/0.871, KNN80 0.780/0.813.
These cases run without error and give identical output on refit: n_train=30, M=2, dataset=None,
a single benchmark, a 1-query benchmark, all-wrong labels, and a single test query. At 24k training queries,
fit takes 9.4 s and scoring takes 1 ms/query (limits: 180 s and 20 ms).

## Ablation (CV = mean over 3 fold seeds; LODO = official)
| variant | CV J | acc | rare@1 | LODO J |
|---|---|---|---|---|
| KNN k=80 | 0.8580 | 0.7261 | 0.2639 | 0.7504 |
| + macro weighting, + shrinkage (b=0) | 0.8654 | 0.7328 | 0.2652 | 0.7545 |
| + rare term b=b* | 0.8668 | 0.7278 | 0.2779 | 0.7590 |
| + novelty gate (= v3) | 0.8681 | 0.7291 | 0.2779 | 0.8214 |
| **+ difficulty-conditioned stats (final)** | **0.8726** | 0.7295 | **0.2861** | 0.8282 |
| final, step 3 without difficulty (bw=∞, benchmark means) | 0.8599 | 0.7208 | 0.2782 | 0.8045 |
| final without gate / without rare term (b=0) | 0.8701 / 0.8671 | 0.729 / 0.729 | 0.283 / 0.276 | 0.758 / 0.833 |
| final, rare weight 0.5 / 1.5 / 2 × b* | 0.8699 / 0.8728 / 0.8712 | 0.728–0.730 | 0.284–0.286 | |

- Difficulty conditioning is the key: plain benchmark means are 1.3 pp J *worse*. With it, the rare term costs no
  accuracy, and the derived b* sits at the optimum of the b sweep.
- Fold-seed robustness (5 CV fold seeds): final beats KNN80 on every seed, ΔJ = +2.2/+0.8/+1.3/+0.4/+3.0 pp
  (mean +1.6) and rare@1 +1.5 to +4.4 pp. The official seed is on the favourable side: the 5-seed mean is J 0.871
  (KNN80 0.855). Expect the test score nearer 0.871 than 0.878.
- Effective number of models used as top-1: 7.2 for final vs 8.4 for KNN80. The gain is better targeting, not more spread.
- Per-count recall@1 (nc = 1/2/3 correct models): KNN80 0.124/0.263/0.386, final **0.137/0.311/0.424**.
- Paired bootstrap (official folds, within-benchmark resampling): final − KNN80 = +2.2 pp J (P(≤0)=0.016); final − (b=0) = +1.2 pp
  (P=0.05); final − v3 = +0.7 pp (P=0.18, suggestive). One-parameter changes (k_h, bw, μ, k_d, step-2 k/τ, gate
  offset/τ) lose 0.1–0.4 pp, so this is a flat optimum.
- Per benchmark vs KNN80 (official folds): rare@1 is better on 10/15 benchmarks, including most of those with many rare queries
  (meld .11→.17, mmlupro .16→.21, korbench .35→.38, kandk .61→.67, gpqa .04→.19); livecodebench and finqa are
  unchanged, and bbh is worse (.33→.23, n=30). The main accuracy loss is korbench (−3.7 pp).
- Caveat (least certain component = rare term): b=0 beats b* on LODO (0.833 vs 0.828), on val (0.852 vs 0.841;
  184 rare, 3-query gap) and on LODO of both 13-model pools (−1.1/−0.3 pp), but loses on CV (3 seeds; pools
  +0.9/+0.5 pp). Rare-expert knowledge transfers within benchmarks, not across them. Kept b* because CV is the
  largest sample. 0.5b* and a stricter rare-only familiarity gate were washes.

## Tried and rejected (CV J)
- Other rare estimators (rarity-weighted votes y/n_correct, P(rare|x)·P(m|rare,x) from rare-only neighbours,
  exclusivity factorisation): 0.855–0.867.
- MLP on embeddings (BCE 0.851, listwise CE 0.79–0.83). MLP+KNN ensembles: 0.856–0.868.
- TF-IDF similarity added (0.863–0.865), ridge "supervised metric" (0.856–0.865), softmax neighbour weights,
  multi-scale k (0.870).
- Step-3 variants (vs 0.8726): full outcome-profile kernel (0.873–0.874), difficulty × similarity kernel
  (0.844–0.870), ridge difficulty (0.8726), predicted rare-rate as 2nd kernel dim (0.867–0.873), local residuals vs
  benchmark×difficulty (0.856–0.870). The last suggests (benchmark, difficulty) carries most of the usable local signal.
- Per-benchmark μ chosen inside fit() by leave-self-out validation (to recover korbench's local structure):
  0.865–0.868 vs 0.878 on official folds. The selected μ jumps between 0 and 1, so the selection fits noise.
- Aggressive gates (offset 0): −1.3 to −2.6 pp CV J.
