# LGK: local KNN + global kernel-ridge averaging. Result: no reliable gain over the best baselines

**Bottom line.** I did not find a router that reliably beats the best baseline.
- **Development splits (10 x 3):** the submitted router (LGK) scores 73.94, +0.26 over KNN-160.
- **Untouched confirm splits:** 73.05, which is 0.11 *below* KNN-160.
- **Intervals:** every paired interval against the strongest baselines (KNN-80/160, prev_agent) contains 0.

LGK is the best of my candidates on every check. It is deterministic, fits in about 3-7 s and is pool-agnostic. It
is still a tie with the best baseline, not a win.

## Algorithm (`router.py`)
For each model j, two estimates of p_j(x) = P(model j answers query x correctly), averaged with equal weights:
1. **BSK, benchmark-shrunk KNN (local, non-parametric).** A Beta-binomial posterior mean over the k=80 nearest
   training queries (cosine on the paper's embedding). Its prior has strength k and is centred on model j's
   accuracy on the query's benchmark. The benchmark posterior P(b|x) is the label share among the 20 nearest
   neighbours (`train.dataset` is used only in fit, as a grouping signal):
   `bsk_j = (#correct_j in kNN + k * sum_b P(b|x) A[b,j]) / 2k`.
2. **KRR, kernel ridge regression (global, smooth, closed form).** It regresses the 0/1 correctness vector on the
   embedding with kernel exp((cos-1)/0.2) and ridge 10, centred on each model's mean accuracy: one GPU linear solve.

`score_j = 0.5 bsk_j + 0.5 krr_j`. `LGA_GLOBAL=lr` swaps KRR for a joint per-model logistic regression, which is the
earlier **LGA** router. Nothing in it depends on model names, benchmark names or M.

**Why the averaging helps.** A local estimator and a global one fail on different benchmarks. Per-benchmark accuracy
over 48 of my own splits, with LR as the global member:
- On aime, gpqa and mathbench, LR is better: 80.5 / 60.9 / 98.1 against KNN's 77.9 / 58.5 / 95.1. It pools
  evidence from related benchmarks.
- On the code benchmarks, LR is poor: humaneval 65.9, mbpp 71.9, against KNN's 78.4 and 76.5.
- The average keeps most of the good side of each and gains 0.3 to 1.0 on bbh, finqa and medqa. The two
  estimators' model-centred predictions correlate at 0.95, so this is mostly variance reduction, not new per-query
  signal. KRR is a smoother global member than LR and is slightly better.

## Results (evaluate.py; both routers are deterministic, so seed sd ≈ 0)
| router | AvgAcc 10x3 | Gain@B | Gap@O | hard@1 | AvgAcc confirm |
|---|---|---|---|---|---|
| **LGK (submitted)** | **73.94** | 5.73 | 20.60 | 27.69 | **73.05** |
| LGA (BSK + LR) | 73.87 | 5.47 | 20.70 | 27.00 | 72.95 |

Paired dAvgAcc of LGK [point, 95% interval]:

| reference | 10 splits x 3 seeds | confirm |
|---|---|---|
| knn80 | +0.32 [-0.19, 0.80] | +0.52 [-0.03, 1.03] |
| knn160 | +0.26 [-0.20, 0.75] | **-0.11 [-0.61, 0.41]** |
| logreg1 | +0.75 [+0.02, 1.61] | +0.49 [-0.25, 1.26] |
| cluster30 | +0.75 [+0.21, 1.29] | +0.31 [-0.17, 0.84] |
| prev_agent | +0.43 [-0.07, 0.95] | +0.09 [-0.40, 0.62] |
| LGA | +0.07 [-0.30, 0.51] | +0.11 [-0.30, 0.54] |

**`--confirm` calls made: 2.**
- Call 1 was LGA.
- Call 2 was LGK, made after LGK had beaten LGA on my own splits: +0.14 ± 0.08 on 48 fresh splits.
- LGK was then also better on dev and on confirm.

## Ablation (10 splits x 3 seeds unless noted)
| router | AvgAcc |
|---|---|
| BSK alone | 73.39 |
| LR alone / KRR alone (own 48 splits) | 72.48 / ≈ KNN-160 |
| KNN-80 + LR, no benchmark prior (`LGA_TAU=0`) | 73.72 |
| BSK + LR (LGA) | 73.87 |
| BSK + KRR (LGK, submitted) | 73.94 |
| LGK without the benchmark prior (KNN-80 + KRR) | 73.72 |
| LGK with KRR h=0.5, ridge 30 | 73.77 (the 0.2 edge of the chosen setting is partly selection) |
| LGA with k=40 / k=160 instead of 80 | 73.62 / 73.70 (sensitivity is about the size of the gain) |
| LGA + 4x k-means (K=32) | 73.88 (k-means adds only seed noise) |

The KRR bandwidth and ridge came from a small grid of 9 settings on 24 own splits, where the neighbouring settings
were within ±0.1. The chosen setting was then validated on 48 fresh splits.

**Pool robustness (36 random sub-pools of 13 models and 10 benchmarks), vs KNN-160:** LGK +0.67 ± 0.16, LGA
+0.52 ± 0.20, BSK +0.45, KNN-80 +0.26.

## What I tried and what did not work
Each result is paired against the strongest router at that point: KNN-80 + benchmark prior (≈73.45), then LGA, then
LGK. All on my own splits (ids 100-171, disjoint from the dev and confirm splits).
- **KNN variants.** k from 20 to 320, prior strength, several k averaged, empirical-Bayes shrinkage per benchmark,
  near-duplicate up-weighting: ±0.1. Softmax similarity weights: -0.4 to -3. Neighbours restricted to the same
  benchmark: -0.3. k and prior chosen per benchmark by leave-one-out: -0.1 to -0.5.
- **Other similarity spaces.** TF-IDF of text or prompt mixed in: -0.1 to -0.9. Whitened or PLS-projected
  embeddings: ±0.1. A learned NCA-style attention metric: -0.9. Two-hop label diffusion: -0.02.
- **Other global models.** An MLP multi-task head: 71.6. TF-IDF logistic regression: -0.2 to -1.1 as a third member.
  Hierarchical (per-benchmark) logistic regression: ±0. The "which model" objectives, softmax (RouterDC-like) and
  pairwise Bradley-Terry: -0.25 to -3. KRR centred on the benchmark prior: -0.2 to -0.5. KRR with 1/n_b weights:
  ±0.03.
- **Combination and decision rules.** A context-gated stacker fitted to a smoothed AvgAcc on cross-fitted
  predictions: -0.15 to 0. Its learned weights reproduced plain averaging. A per-benchmark mixing weight: +0.14 ±
  0.08 (not kept). Copeland pairwise wins instead of mean accuracy: -0.3 to -0.4.
  A per-query gate weighting KRR by its GP posterior variance: ±0.02. Transductive label propagation over a kNN
  graph of training plus test queries: -0.04 to -0.57 (12 splits). Conservative rules that keep the predicted
  benchmark leader unless the local evidence beats it (a bonus, or a paired z-test over the neighbours): -0.13 to -0.80.
  Local deviations from the benchmark leader are useful on average, even on the near-tie benchmarks.
- **Other signals.** Low-rank (PCA) denoising of the 20-model local deviation: -0.1 to -0.8. Per-model completion
  length of the neighbours: 0. A benchmark prior smoothed toward related benchmarks: +0.1.
- **Benchmark identity alone.** Routing to the fixed best model of the true benchmark scores 72.2, against 75.3 for
  the test-hindsight Dataset Oracle. Most of the KNN-to-Dataset-Oracle gap is the oracle's own winner's curse on
  tiny benchmarks (aime has 13 test queries per split), so it cannot be recovered.

## Why there is no reliable gain
Every estimator built on this embedding lands at 73.4-73.9. AvgAcc weighs small benchmarks as much as large ones,
so the paired interval against the best baseline is about ±0.5-0.6. A reliable win would need about +0.7 of genuine
per-query signal. Nothing I tried found per-query signal beyond what nearest neighbours already capture. That
includes local, global, learned-metric, text, length, ranking and stacking approaches. The repeatable +0.2-0.3 from
averaging a local and a global estimator is variance reduction, and it is too small to come through the final
scoring.

The submitted `router.py` has the same code as the confirmed LGK file (only the docstring differs; its picks
reproduce exactly).
