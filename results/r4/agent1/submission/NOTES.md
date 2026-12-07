# Router notes — outcome: no reliable gain over the best baseline (kNN-160)

**Submitted router (`router.py`)**: p_j(x) = 0.5 · mean of 10 multi-output MLPs (3584→256 GELU, dropout 0.5, 20 epochs
AdamW, BCE on all M scores at once) + 0.5 · mean over k∈{80,160,320} of the cosine-kNN mean score of model j;
route to argmax_j p. Pool-agnostic, deterministic per seed (CPU and GPU checked), fit 5–12 s, score <0.1 ms/query.
Robustness: runs without error on pools of M = 2, 5, 13 and training sets of n = 50, 200 (smaller than its k=320; k is
capped at n), on CPU and GPU.
Why: top-1 over 20 noisy per-model estimates is variance-limited. A smooth global model and a multi-scale local average
make partly independent errors, so averaging them reduces that variance.

| router | dev 10×3 AvgAcc | vs knn160 | confirm AvgAcc | vs knn160 | vs knn80 | vs prev_agent |
|---|---|---|---|---|---|---|
| **submitted ensemble** | 74.03 | +0.35 [−0.12, 0.93] | 73.31 (call #1) | +0.15 [−0.38, 0.66] | +0.78 [0.18, 1.34] | +0.36 [−0.19, 0.94] |
| ensemble + duel | 74.13 | +0.46 [−0.10, 1.10] | 73.48 (call #2) | +0.32 [−0.13, 0.84] | +0.95 [0.25, 1.61] | +0.53 [0.06, 1.07] |
| soft duel, kNN base | 74.08 | +0.41 [−0.21, 1.10] | 73.31 (call #3) | +0.15 [−0.36, 0.70] | +0.78 [0.10, 1.43] | +0.35 [−0.13, 0.89] |

Submitted on dev: Gain@B 5.80, Gap@O 20.51, hard@1 27.68, seed sd 0.05. With 5 seeds: 73.98, vs knn160 +0.30 [−0.20, 0.86], seed sd 0.08. On confirm: Gain@B 6.03, Gap@O 20.88,
hard@1 26.60, and above cluster30 +0.57, logreg1 +0.75, dsroute1 +1.09 (all lower bounds > 0).
**`--confirm` calls: 3.** **The interval against kNN-160 includes 0 on dev and on confirm**, so I expect a tie.

**Duels and why I dropped them.** Duel stage: for the top-3 models, compare each pair on the K=40 nearest training
queries where exactly one of the two is correct, then rank by summed win rates. Before calls #2/#3 I fixed the rule
"switch only if confirm ≥ incumbent". Call #2 passed (+0.17 [−0.23, 0.65] vs ensemble) and call #3 failed. I then
overrode the switch: with 50% or 70% of each training set (3 subsample settings, same test sets), the ensemble keeps
+0.33/+0.30/+0.33 over kNN-160 and the multi-scale kNN alone keeps +0.27 each time, but the duel *loses*
−0.19/−0.10/−0.12 vs the ensemble. On dev, K=20 gives 73.77 and K=80 gives 73.62. Its gain is tied to one training
size, and the hidden pools have other sizes.

**Ablation (dev 10×3)**: kNN part 73.72, MLP part 73.74, both 74.03. 5 members 73.97, MLP + kNN-160 only 73.88,
MLP weight 0.7 73.96 (all within the noise of the submission). Most of the gain is aime (13 test queries per split,
one query = 0.5 AvgAcc). Sub-pools of 6–14 models: ensemble ≥ best of {kNN-160, benchmark-mean} in ~80% (mean +0.13).

**Tried and failed (harness on dev splits 0–9; kNN-160 = 73.68, ensemble 74.06)**. Benchmark-level: train-best model
72.17; within-benchmark kNN + hierarchical shrinkage 70.3–73.8; benchmark-mean view 73.7–73.9; per-benchmark LOO
gating 73.17; benchmark-centroid-removed embeddings 71.6–73.75; prompt-template groups 73.2–73.7. Smoothers: kNN
40/80/320 73.24/73.62/73.52; LOO-bandwidth kernel 73.84; informative-rows kNN 73.97; kNN in learned MLP space 73.71;
TF-IDF kNN 71.4–73.2; SVD denoising (worse); k-means as third view +0.08; wide ensembles of up to 5 views (2 MLP configs,
multi-scale kNN, k-means, informative-row kNN) 73.91–74.14, so variance reduction by averaging is saturated at 2 views; density-adaptive
MLP/kNN weight (sigmoid of mean neighbour similarity) 73.81–74.09. MLP: standardised input 71.5–72.4, aux heads
73.2/73.6, listwise loss 71.9, distilled targets 73.5, 1/n_benchmark weights 72.96, benchmark input 73.74, variance
penalty ±0.05. Other: soft-argmax AvgAcc stacker 73.47; local-competence estimator selection 73.17–73.82; global
pairwise "a beats b" classifiers 73.1–73.4; duel with regional prior 73.67–74.11; bagged duels 74.15–74.24;
completion-token cues (hurt); neighbours reweighted by closeness to the query's MLP-predicted
difficulty (r=0.60 with the truth) 72.2–73.7 alone, 73.1–74.0 with the MLP, and even with the *true* difficulty of the
test query ≤74.05. So difficulty carries no routing signal beyond the neighbourhood.

**Noise ceiling**: for near-duplicate pairs in the same benchmark (cosine >0.95, 2,697 queries; mostly bbh, korbench,
meld), the per-model correctness residuals (Y − benchmark mean) of a query and its twin correlate only 0.20 (random
same-benchmark pairs: 0.01). Routing a query by its twin's outcomes scores 66.0% vs 65.5% for the in-sample benchmark-best
model (oracle 87.5%). So the Oracle gap is overwhelmingly per-query randomness in which models succeed, not structure.

**Why no reliable gain**: every estimator on this embedding lands at 73.7–74.2, about the hindsight Dataset Oracle
(74.10). Picking per benchmark *in hindsight* the best of 9 estimators gives 74.56, only +0.9 over kNN-160, while the
paired bootstrap half-width is ≈0.5–0.6. Query-level structure exists only where benchmarks have subtasks (korbench,
bbh, kandk), and local methods already capture it. The rest is tiny-benchmark noise. Routing wants more smoothing
(k≈80–320) than calibration does (LOO Brier: k≈40). The ensemble's +0.3 over kNN-160 is the only gain consistent
across dev, confirm and every subsample setting, and it is too small to establish.
