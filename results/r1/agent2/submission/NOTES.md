# Rare-gated expected-utility router (RGEU)

## Algorithm (`router.py`; numpy/sklearn + optional torch for kNN; fit ≈ 35 s, score < 0.4 ms/query)
For a query x, with cosine neighbours in the training set:

    score_m(x) = P_m(x) + lam * g(x) * pi(x) * R_m(x)

* `P_m(x)`  — accuracy term: mean over an **ensemble of 6 k-means partitions** (K ∈ {32,64,128} × 2 seeds) of the
  accuracy of model m in the cluster x falls into (final version; the first version used 80-NN accuracy, see table).
* `pi(x)`   — fraction of those 80 neighbours that are *rare* queries (only 1–3 models correct).
* `R_m(x)`  — P(m correct | query is rare, x): rare-expert profile. Estimated from the rare neighbours inside a
  much **wider** neighbourhood (k_r=640) and shrunk with pseudo-count a=20 toward a **benchmark-level** rare
  profile (benchmark mixture = vote of the k_d=40 nearest neighbours' benchmark labels), which is itself shrunk
  (b=20) toward the **global** rare profile. (Hierarchical Beta/Dirichlet shrinkage: local → benchmark → global.)
* `g(x)`    — benchmark-recognition gate: 1 if >= 95% of the 40 nearest neighbours belong to one training
  benchmark, else 0.
* weight lam_eff = lam / P_train(rare) with lam=2 (=16.5 on this pool; the per-query value of a rare hit in J is ∝ 1/#rare,
  so this scaling transfers to pools with a different rare rate). Tie-break by global accuracy. `train.dataset` is used only in fit() as a grouping signal.

**Why it should help rare experts.** J = avg_acc + 0.5·rare@1, so the expected gain of routing x to m is
≈ w·P(m ok|x) + λ'·P(m ok AND x rare|x) = w·P_m + λ'·pi·R_m: a plug-in Bayes decision for the actual objective.
The extra term only matters where the neighbourhood is hard (pi high), and there it moves the choice from the
model that is *usually* best to the model that is *right when almost everyone fails* (e.g. on one logic benchmark the
overall-best model solves 37% of the rare queries, the rare-best model 67%). Rare events are sparse (≈12% of
queries), so the 80-NN contains ~10 of them — far too few to rank 20 models; R therefore uses multi-scale
pooling (640-NN + benchmark + global). The gate exists because a rare-expert profile is task-specific: when the
query is not confidently recognised as one known benchmark (unseen task), borrowing another task's rare experts hurts.

## Results (5-fold CV; LODO = leave-one-benchmark-out; same evaluator)
| router | CV J | CV acc | CV rare@1 | rare@3 | LODO J | LODO rare@1 |
|---|---|---|---|---|---|---|
| KNN k=40 (start) | 0.835 | 0.715 | 0.240 | 0.512 | 0.745 | 0.168 |
| KNN k=80 = A0 (no rare term) | 0.856 | 0.725 | 0.262 | 0.505 | 0.750 | 0.180 |
| RGEU v1 (P = 80-NN accuracy) | 0.871 | 0.727 | 0.290 | 0.526 | 0.752 | 0.186 |
| k-means ensemble P alone (no rare term) | 0.868 | 0.734 | 0.268 | 0.523 | 0.767 | 0.183 |
| **RGEU final (k-means-ensemble P + rare term)** | **0.877** | 0.733 | 0.288 | 0.535 | 0.764 | 0.183 |

val split (fit→val): KNN80 J 0.837, RGEU v1 0.847, RGEU final 0.862. The rare term adds +0.9 pp CV J (+2 pp rare@1)
on top of either accuracy estimator and is neutral on LODO thanks to the gate. Single k-means partitions are
seed-sensitive (K=64: CV 0.872–0.875, LODO 0.782–0.798; K=128: 0.865/0.765), hence the multi-scale/multi-seed average.
Seed robustness: with ctx seed=1 (different k-means seeds) the final version gets CV J 0.872 (acc 0.730, rare@1 0.284)
vs 0.877 at seed 0, i.e. ~0.5 pp seed noise; val J over seeds 0/1/2 = 0.862/0.854/0.847 (mean 0.854 vs v1 0.847, KNN80 0.837); same seeds with the rare term removed (lam=0): 0.839/0.841/0.823 (mean 0.834, rare@1 0.219 vs 0.255, acc equal) -> the rare term is worth +2 pp val J; removing the gate gives val J 0.868 (seed 0), i.e. the gate costs ~0.5 pp in-distribution in exchange for robustness on unseen tasks; val J for lam=1/2/4 (seed 0): 0.857/0.862/0.855 (flat); its CV edge over v1 is within noise, the clearer gains are on val/LODO/pool tests.
Pool-transfer proxy for the final version (CV, the first two of the 13-model subsets): J 0.919 / 0.905 vs KNN80
0.897 / 0.886 and v1 0.903 / 0.892 (+1.9–2.2 pp over KNN80). Below: v1 (kNN P) numbers. Pool transfer proxy (random 13-of-20 model subsets, 4 draws):
RGEU beats KNN80 on CV J in 4/4 (+0.5–0.7 pp) and is ≥ KNN80 on LODO in 3/4; lam∈{1,2,4} is flat on those pools (±0.2 pp).
Rare@1 by #correct models (CV): 1 → 0.131 (KNN40 0.111), 2 → 0.302, 3 → 0.421.

## Ablations (CV J / LODO J; rows used lam=16 fixed, equivalent to lam=2/P(rare))
* no gate (A2): 0.873 / **0.727** — gate costs nothing in-distribution (within noise) and is essential under shift (+2.4 pp LODO).
* R local only, k_r=80, no shrinkage (≈ lam·P(m ok & rare) from 80-NN): **0.845** / 0.742 — noisy rare estimate *hurts* accuracy; pooling is the key.
* R from 80-NN + shrinkage: 0.865 / 0.747; k_r=320: 0.863; k_r=1280: 0.869 / 0.740 (too coarse for LODO).
* benchmark-level prior removed (prior = global, b=∞): 0.870 / 0.746; no prior at all (a→0, k_r=640): 0.867 / 0.751.
* constant pi (rare term not gated by local difficulty): 0.862 / 0.751 — difficulty gating gives ~+0.9 pp.
* lam=8/16/32: 0.869/0.871/0.864 (flat optimum). Gate threshold 0.9: 0.869 / 0.747.

## Other things tried (CV J)
* KNN with softmax similarity weighting (temp 0.02–0.05): worse (0.80–0.84) — near neighbours are noisy, broad pooling wins.
* Difficulty-stratified model: P(benchmark|x)·P(#correct=c|x)·T[benchmark,c,m] tables, reweighting c∈1..3: 0.853–0.863.
* MLP (2560→256→2M, multi-label BCE on correct and correct&rare, 3 seeds): 0.850 alone, 0.862 with rare head; blending its P into RGEU: CV no gain (0.870), LODO +0.6–0.9 pp; dropped for simplicity/determinism.
* Rare-expert R from a linear softmax trained on rare queries only (soft labels): alone as good as kNN-R at picking
  the expert given rarity (0.261 vs 0.259) but blending it in lowered CV J (0.847–0.856).
* Shrinking P toward benchmark-level accuracy (a_p=20/80): 0.870–0.871 / 0.747–0.749 — no gain. k_p=40/160 instead of 80: −1–1.5 pp.
* Weighting rare neighbours by 1/#correct (cw): 0.867–0.869; soft rarity (also learn from 4–6-correct queries, soft_beta):
  0.871–0.872 / 0.754 — within noise, left off.
* Ceiling analysis: even if the router were told which queries are rare, the best estimators pick a correct model on only
  ~27% of them (in-sample per-benchmark rare-best model: 32%), so rare@1 is mainly limited by how well rare experts
  can be identified from the embedding; RGEU reaches 0.289 vs 0.262 for KNN80.
