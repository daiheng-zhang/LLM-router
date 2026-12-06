# Rare-aware multi-scale KNN router

## Algorithm (`router.py`; closed form, numpy only: fit 0.7 s on 8k queries, score < 0.2 ms/query)
    score_m(x) = p_m(x) + λ · ρ(x) · q_m(x)
* `p_m`: accuracy of model m on the k=80 nearest training queries (embedding cosine).
* `ρ`: fraction of those neighbours that are *rare* (1–3 solvers), i.e. a local P(rare|x).
* `q_m ≈ P(y_m=1 | rare, x)`: the **rare-conditional profile**, estimated at *benchmark scale*. It is Σ_d π_d(x)·P(y_m | rare, d), where π is the benchmark vote of the 50 nearest neighbours and each profile is shrunk to P(y_m|d) with 2 pseudo-counts. It is mixed with the rare neighbours among the 300 nearest (α=1000).
* **Uncertainty fallback:** the profile is shrunk toward the pool-wide rare profile with weight g = max(1 − max π, (t_d̂ − s₁₀(x))/0.2), clipped to [0,1]. s₁₀ is the query's mean top-10 similarity; t_d̂ is the median leave-one-out top-10 similarity within the voted benchmark. Novel queries do not inherit a neighbouring benchmark's specialist.
* `λ = κ·0.5·N/N_rare` (κ=2): the objective's relative weight on a rare hit, giving a plug-in Bayes decision for E[J gain]. It adapts to the pool's rare rate.

**Why:** the models that solve a task's *hard* queries differ from its best models on average. On k-and-k, the overall-best model solves 37% of rare queries and the best rare specialist 67%. A neighbourhood has only ~10 rare queries, too few to learn this ranking; a whole benchmark has enough. **In practice the term is a tie-breaker:** it changes 32% of KNN80's top-1 picks, always to a model whose local accuracy is only slightly lower (median gap 2.5 pp, below KNN's ~5.6 pp sampling SE). On those queries overall accuracy is flat (0.657 → 0.649) while rare accuracy rises 0.185 → 0.241. Pool-agnostic: uses only Y, embeddings and `train.dataset` (in fit).

## Results (J = avg_acc + 0.5·rare@1)
| router | CV J | acc | rare@1 | 5-seed CV J | val J | LODO J |
|---|---|---|---|---|---|---|
| KNN k=80 | 0.856 | 0.725 | 0.262 | 0.855 | 0.837 | 0.750 |
| k-means K=32 (best baseline) | 0.862 | 0.733 | 0.259 | – | – | – |
| profile, no fallback | 0.876 | 0.735 | 0.282 | 0.873 | 0.860 | 0.740 |
| + max-π fallback | 0.870 | 0.731 | 0.278 | 0.875 | 0.854 | 0.746 |
| **+ novelty fallback (final)** | **0.873** | 0.732 | 0.281 | **0.876** | 0.850 | **0.760** |

* **Bootstrap** (ΔJ, 95% CI, benchmark-stratified): CV final − KNN80 +1.7 pp [+0.2, +3.2]. CV final − no-fallback −0.3 [−1.1, +0.5]. LODO final − no-fallback +2.0 [+0.5, +3.5]. LODO final − KNN80 +0.9 [−0.5, +2.5].
* **By solver count** (recall@1, KNN80 → final): 1 solver 0.124 → 0.134, 2 solvers 0.263 → 0.284, 3 solvers 0.386 → 0.412. rare@3 0.505 → 0.537. Single-solver queries remain essentially unsolved: profiles built only from 1- or 1–2-solver queries, or up-weighting them, do not help (J 0.860–0.872).
* **Unseen-pool proxy** (4 random 13-model pools): 0.907/0.917/0.898/0.936 vs KNN 0.895/0.905/0.886/0.929. Without hardness conditioning: 0.897/0.912/0.887/0.929. The conditioning is what transfers.
* **Harder shift** (13 models × 6 benchmarks, 4 draws): 0.813/0.927/0.926/0.957 vs KNN 0.812/0.905/0.948/0.955. The loss is in a small-benchmark-heavy draw. Macro-weighting p by N/(D·n_d) (`dsw=1`) fixes it (0.941), but costs on the full pool (5-seed 0.8734, val 0.839), so it is off.
* **LODO:** without the fallback, unseen k-and-k borrows a wrong specialist (rare@1 0.66 with KNN → 0.36). The novelty signal restores 0.49 and lifts livecodebench 0.04 → 0.17. Val (one 1.6k split, SE ≈ 1 pp) dips slightly with the fallbacks; 5-seed CV does not.
* My k-means K=32 reimplementation (weaker than the official 0.862 on CV) gets CV 0.840, 5-seed 0.842, val 0.810, LODO 0.759. On unseen benchmarks the final router only matches a coarse cluster router; its advantage is in-distribution (+3.4 pp over this reimplementation on 5-seed CV).
* Deterministic; works on degenerate pools (50 queries, 5 models, benchmarks without rare queries).

## Ablation (CV, default folds, no fallback)
| variant | J | acc | rare@1 |
|---|---|---|---|
| full profile term | 0.876 | 0.735 | 0.282 |
| no rare term (= KNN80) | 0.856 | 0.725 | 0.262 |
| profile not rare-conditional (q = P(y_m\|d)) | 0.854 | 0.726 | 0.257 |
| pool-wide rare profile (no benchmark grouping) | 0.853 | 0.726 | 0.255 |
| local-only rare profile (α=3) | 0.861 | 0.723 | 0.276 |
| ρ ≈ benchmark-level rarity | 0.870 | 0.730 | 0.278 |
| oracle ρ (true rare flag; diagnostic) | 0.864 | 0.731 | 0.267 |

Hardness conditioning is essential. In the final configuration (with fallbacks), the unconditional profile gives 5-seed CV 0.862 vs 0.876 and LODO 0.753 vs 0.760. Benchmark scale is also right (purely local or global profiles lose). Even an oracle rare flag is worse, so the term is hardness-aware shrinkage, not a rare detector (ρ's AUC ≈ 0.69). Sensitivity: κ = 1/1.5/2/3 gives 0.867/0.873/0.876/0.869. k 80–100, kd 25–100 and τ 0.2–0.3 are flat over 5 seeds. τ=0.05 over-triggers (0.859).

## Tried and rejected (CV J)
* Rarity-weighted KNN targets at the same scale: 0.838–0.852. Local rare counts are too noisy, which motivated the multi-scale design.
* MLPs on embeddings: 0.846–0.870. Learned pool-agnostic stacker over per-model features: 0.836 (listwise) and 0.866 (BCE).
* Similarity temperature, benchmark or k-means priors on p, multi-k p, cluster-level or difficulty-stratified profiles, rare window 1–5: 0.853–0.875. Linear π classifier and prompt TF-IDF retrieval tied on default folds but not over 5 seeds (0.8755, 0.869).
* Hard trust region / explicit SE-based tie-break instead of the additive score: 0.863–0.873. Always using the global profile: LODO 0.758 but CV 0.854. Damping the whole rare term by novelty: CV 0.867–0.870, LODO 0.749–0.753. Blending p toward a coarse k=300 estimate for novel queries: CV 0.871–0.873, LODO 0.752–0.762, i.e. noise.
