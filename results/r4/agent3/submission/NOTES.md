# SKR-L: shrunk similarity-kernel router with a prompt-length term

**Bottom line: no reliable win over the best baseline.** SKR-L is the most defensible router I found.
* On the confirm splits it is significantly better than k-means/Avengers, dsroute, KNN k=80 and my own earlier version.
* Against **KNN k=160** its paired interval still includes 0 (+0.29 [-0.28, 0.89]).
* In simulated smaller pools it only ties the best KNN k.

I don't expect it to pass the hidden test ("interval above 0 against the best baseline, on fresh splits and the unseen pool").

## Algorithm (`router.py`)
* No learned weights, 3 constants, deterministic, fit ≈ 3 s, score ≈ 0.2 ms/query.
* score_j(x) = K_j(x) + λ·Σ_d P(d|x)·acc_dj + g·Σ_d P(d|x)·z_d(x)·b_dj
* **K_j(x)**, the key component: Nadaraya-Watson estimate of model j's accuracy near x, with softmax(cos/T) weights,
  T=0.08, over the 1000 most similar training queries.
  * Inside tight template clusters (the subtasks of bbh and korbench) the weight lands on a few near-duplicates.
  * Elsewhere it pools broadly, including across related benchmarks, which helps the tiny benchmarks.
* **Benchmark term** (λ=0.5): shrinks the local estimate toward the model's training accuracy on the benchmark.
  P(d|x) = benchmark share among the 10 nearest training queries. `train.dataset` is only a grouping label in fit.
* **Length term** (g=1): per benchmark, z = standardised log prompt length (clipped to ±3).
  b_dj = cov(z, Y_j), shrunk by n_d/(n_d+300) and centred over models. It is an observable difficulty covariate
  (example: kandk puzzles with more people).

## Results (AvgAcc / Gain@B / Gap@O / hard@1; paired dAvgAcc [95% CI]; the router is deterministic, so seed sd = 0)
| | 10 dev splits × 3 seeds | confirm (10 × 3) |
|---|---|---|
| **SKR-L (final)** | **74.03** / 5.85 / 20.49 / 27.96 | **73.45** / 6.31 / 20.71 / 27.44 |
| vs knn160 | +0.36 [-0.25, 0.89] | +0.29 [-0.28, 0.89] |
| vs knn80 | +0.42 [-0.44, 1.09] | +0.92 [0.35, 1.55] |
| vs cluster30 (Avengers) / cluster64 | +0.84 [0.31, 1.39] / – | +0.71 [0.19, 1.21] / +0.68 [0.01, 1.31] |
| vs logreg1 / prev_agent / dsroute1 | +0.85 [-0.10, 1.78] / +0.53 [0.07, 0.93] / – | +0.88 [-0.02, 1.76] / +0.49 [-0.04, 1.06] / +1.23 [0.62, 1.89] |
| vs SKR (no length term) | +0.15 [-0.10, 0.38] | +0.35 [0.12, 0.60] |
| SKR (no length term) | 73.88 / 5.58 / 20.66 / 26.76 | 73.10 / 5.66 / 21.11 / 26.21 (vs knn160 −0.06 [−0.55, 0.50]) |

Other refs, 10 dev splits × 3 seeds: knn20 +1.96 [1.05, 2.77], knn40 +0.79 [−0.05, 1.54], cluster16/32/128 +1.11/+1.01/+1.06 (all > 0), logreg0.3 +0.89 [−0.00, 1.73], logreg3 +1.64, dsroute10 +1.53, best single +3.52.

**Confirm calls: 2.**
1. SKR, which tied knn160.
2. SKR-L. The length term was added on dev evidence only, but after I had seen the first confirm result.

## Ablation
* **evaluate.py** (10 dev splits; SKR = 73.88):
  * kernel only (λ=0): 73.80
  * benchmark mean only (λ→∞, ≈ dsroute): 72.43
  * T=0.04: 73.57; T=0.16: 73.76
  * length term with λ=0: 73.94
* **My own harness** (70 extra random splits, ids 100-169; same data, different partitions):
  * Replacing the softmax kernel by plain KNN while keeping the benchmark and length terms: −0.41 (k=80) / −0.46 (k=160)
    vs SKR-L, se 0.07. Those variants are only +0.03 to +0.08 over plain knn160. **So the similarity-adaptive kernel is the
    active ingredient.**
  * Per benchmark, SKR vs knn160: bbh +1.8 (0.917, above the dataset-best 0.898), aime +1.9, gpqa +1.1; meld −1.4, mathbench −1.2.
  * Length term vs SKR: +0.19 (se 0.04). Gains: kandk +1.7 to +2.0, meld +1.0, emorynlp +0.8. Loss: aime −1.
* **Stress test, simulated unseen pool** (80 draws of 13/20 models × 10/15 benchmarks, one 70/30 split each):
  * SKR-L 72.20, SKR 72.16, knn40 71.86, knn80 72.19, knn160 71.92, k-means64 71.88.
  * SKR-L − knn80 = +0.00 (se 0.09); − knn160 = +0.28 (se 0.10).
  * The best fixed k moves from 160 to 80, and the kernel's edge depends on the data regime.
  * A first run of this test mistakenly loaded the k-means starter; the numbers above are from the corrected rerun.
* **Smaller training sets:** with 50% / 70% of the training data, SKR's margin over knn80 is +0.08 / +0.38.

## What failed (harness, fresh splits; Δ vs knn160 for the first block, vs SKR-L for the second)
* **Before SKR-L:**
  * KNN restricted to the predicted benchmark: −0.5 to −1.0.
  * Averaging KNN over k ∈ {160, 320, 640}: +0.3 on splits 0-9, −0.02 on fresh splits.
  * Per-benchmark LOO choice of k/T: −0.1 to +0.1. Per-query local-CV choice of T: −0.03 to −0.36.
  * Low-rank "model-capability" denoising of the accuracy vectors: −0.3 to −1.7.
  * TF-IDF prompt kernel: −0.3 to −2.1.
  * Completion-token verbosity as a failure signal: −0.2 to −0.9.
  * Learned metric (soft-NN BCE): −0.3.
  * Averaging with prev_agent: −0.25 (evaluate.py).
* **On top of SKR-L** (Δ vs SKR-L; none adopted):
  * Extra text covariates: +0.02 to +0.07. Bonus or penalty for crossing the predicted benchmark: −0.19 to +0.03.
    Posterior probability of being best as the pick rule: −0.04 / +0.02. Mean-centred embeddings: −0.05 to +0.01.
    Pruning to the top-r benchmark models: −0.30 to +0.01. Label diffusion over the kernel graph: −0.01 to −0.08.
  * Neighbour-difficulty slopes (the previous search's idea): −0.04 to −0.23. Length-aware kernel: −0.07 to −0.36.
    ESS-adaptive sharp/broad kernel: −0.10 to −0.35. Per-model Platt calibration: −0.18. Global-prior tiebreaker: −0.04 to −1.7.
  * Empirical-Bayes shrinkage per benchmark: −0.29 to −0.44 (MSE-optimal shrinkage is not top-1-optimal).
  * Parametric experts: per-model logistic regression −0.09 to −0.46; kernel ridge −1.6 to +0.04; multi-task MLP
    −1.54 alone / −0.29 blended.
  * Within-benchmark kernel on template-removed embeddings: −0.5 to −1.5.

## Why there is no reliable win
The ~18 points between the Dataset Oracle and the Oracle are almost entirely per-query variation that the embedding does
not see. What can be learned is:
1. subtask clusters (bbh, korbench), which the similarity kernel captures;
2. cheap difficulty covariates such as prompt length.

Together they are worth +0.3 to +0.4 points. That is the size of the split-to-split noise of a paired comparison, and a
KNN with the right k (chosen after the fact) recovers most of it.
