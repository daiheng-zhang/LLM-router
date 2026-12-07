# Router v2: KNN + MLP + KNN in a routing-trained metric (listwise NCA)

## Algorithm (`router.py`; v1 = KNN+MLP in `router_v1.py`)
`score_j(x) = ⅓·KNN_j(x) + ⅓·MLP_j(x) + ⅓·NCAKNN_j(x)` (+1e-4 × global model accuracy as a tie-break)
* **KNN_j**: mean correctness of model j over the 160 nearest training queries (cosine).
* **MLP_j**: mean of 4 MLPs (3584→1024 GELU→M sigmoids, dropout 0.5, AdamW, 20 epochs, BCE).
* **NCAKNN_j (new)**: the same 160-NN mean in a learned space z = Wx (3584→128, init 0.05·N(0,1); Adam, 300 steps × 512). The leave-one-out soft-NN estimate P_i = Σ_k softmax_k(−‖z_i−z_k‖²)·Y_k is trained to *route*: loss = −Σ_j softmax_j(5·logit P_ij)·Y_ij (expected accuracy of a soft argmax). Averaged over 2 projections.
* Pool-agnostic, `train.dataset` unused; fit 8–12 s GPU / 5.4 s CPU; score 0.003 ms/query; bit-identical across reruns with the same seed (GPU and CPU).

**Why it works:** cosine neighbourhoods reflect what gte encodes (topic, benchmark). The learned metric pulls together queries on which *the same models win*. The listwise loss is essential: the same NCA trained with BCE is −0.23/−0.01 vs KNN-160 (it learns difficulty, not model choice). Where it gains (NCA-KNN vs KNN-160, 3 seeds × 10 splits):
* **bbh +1.9, to 90.7, above the dataset oracle's 89.9.** bbh mixes 27 sub-tasks, and the metric separates them by winning model. It is the one clear case of query-level routing within a benchmark beating the per-benchmark best model.
* meld +1.1; aime, mathbench and gpqa +0.8 to +2.1 (small, noisy).
* Losses of −0.5 to −0.75 on emorynlp, korbench, livecodebench and math500.

## Results (official `evaluate.py`, 10 splits × 3 seeds; paired Δ [95% CI])
| router | AvgAcc | Gain@B | Gap@O | hard@1 | vs knn160 | vs prev_agent | vs knn80 | vs cluster30 | vs logreg1 |
|---|---|---|---|---|---|---|---|---|---|
| **v2 dev** | 74.13 | 5.98 | 20.39 | 27.36 | +0.46 [−0.06, 0.96] | +0.63 [0.19, 1.08] | +0.52 [−0.19, 1.18] | +0.94 [0.41, 1.46] | +0.95 [0.20, 1.76] |
| **v2 confirm** | 73.58 | 6.42 | 20.59 | 27.07 | **+0.41 [−0.14, 1.08]** | +0.62 [0.16, 1.14] | +1.05 [0.34, 1.74] | +0.83 [0.31, 1.37] | +1.01 [0.22, 1.87] |
| v1 dev | 74.04 | 5.89 | 20.49 | 28.18 | +0.36 [−0.05, 0.79] | +0.53 [0.00, 1.14] | +0.42 | +0.85 | +0.85 |
| v1 confirm | 73.32 | 6.16 | 20.86 | 26.77 | +0.16 [−0.25, 0.55] | +0.36 [−0.23, 0.97] | +0.79 | +0.58 | +0.75 |

On confirm, v2 was also +0.81 [0.10, 1.48] vs cluster64, +1.35 [0.81, 1.93] vs dsroute1 and +0.26 [−0.24, 0.75] vs v1. **`--confirm` calls: 2** (v1, then v2; each fixed before its call).

**Verdict:** significantly above every baseline family on confirm **except KNN-160**. Against KNN-160 it is consistently +0.41 to +0.48 (dev, confirm, 5 seeds), but the CI includes 0 and hard@1 is not better. **Not a reliable win.**

## Ablation and stress tests (official dev 10×3 unless noted)
* KNN-160 73.68 · MLP 73.59 · K+M (v1) 74.04 · **NCA-KNN alone 74.15** (+0.48 [−0.15, 1.09], seed sd 0.09) · K+NCA 74.08 (−0.06 [−0.23, 0.11] vs v2) · v2 74.13 (seed sd 0.03) · v2 with 4 projections, ½ weight on NCA 74.15 · v2 with 5 seeds 74.16 (+0.48 [−0.05, 1.03]). The learned metric carries the gain; the blend stabilises it.
* **Sub-pools** (own harness; 13 random models × 10 benchmarks; 6 splits; Δ vs KNN-160; SE ≈ 0.5, and NCA alone moves by ~0.7 per pool with the seed): v1 +0.78/+0.67/+0.45/−0.01 (mean +0.47); v2 +1.31/−0.09/+1.36/−0.98 (+0.40); v2 with 4 projections +0.11 mean; NCA alone +0.1 to +0.16. **Main risk: on the unseen pool v2 may be no better than v1** (`router_v1.py` is the conservative alternative). v2 is kept for its stronger fresh-split evidence on the full benchmark.
* NCA variants (own harness, Δ vs KNN-160; default +0.26 to +0.41 depending on seed; a single projection ranges −0.15 to +0.53): τ=2 +0.25, τ=10 −0.17; dim 256 +0.13; 150 steps +0.34; k=80/240/320 +0.03/+0.22/+0.16 (k=160 +0.32 on the same seeds); default PyTorch init −0.30; 2-layer projection −0.05 to −0.76; benchmark-balanced loss +0.24; cosine-anchored metric +0.39 (pools +0.04); validation-gated fallback to KNN (gate near-random, worse on 4/5 pools); TF-IDF second view +0.25 to +0.52 (noise); consensus neighbourhood +0.12 to +0.22; model-dropout +0.05; top-k-restricted training −0.34 to +0.11; complementary loss on the K+NCA blend +0.37 vs +0.33. None adopted.

## What did not help (own harness, 10 dev splits; Δ AvgAcc vs KNN-160; sd over splits 0.3–0.6)
* **Benchmark conditioning, every form**:
  * true-benchmark best model −1.5;
  * same-benchmark or up-weighted neighbours −0.3 to −0.5;
  * per-benchmark k by LOO −0.55;
  * benchmark residual correction −0.77 to +0.06 (helps bbh/medqa/mmlupro, −1.7 korbench, −4.9 humaneval);
  * local residual boosting −2.2 to +0.10;
  * cross-benchmark residual transfer −1.7 to +0.09;
  * prev_agent's difficulty model as a member −0.32 vs K+M.
* **Fixed geometry**: centering +0.01, CSLS +0.12 to +0.22, whitening −1.6 to −1.9. **Low-rank label denoising**: −0.3 to −2.9.
* **Stacking** multi-scale KNN: BCE −0.94, listwise −0.07. KNN in an MLP's hidden space: −0.09.
* **MLP variants** (soft targets, aux head, balanced weights, wider, cost multi-task, listwise loss, surface features) and **other estimators** as members (k-means, TF-IDF ridge/KNN, benchmark mean, gradient-boosted trees −1.2 to −1.6 alone, kernel ridge −0.65 to −2.7 alone): none improved K+M.

**Takeaway:** with fixed similarities this embedding has a hard ceiling (KNN-160), and benchmark-aware corrections trade gains for equal losses. The only mechanism that moved the ceiling learns the neighbourhood metric from the routing objective. It is worth about +0.45 on the full benchmark, but it is too small and too pool-dependent to clear the noise reliably.
