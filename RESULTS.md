# AutoRoute r1 (2026-12-05): Opus 5.5 agents design LLM routers on LLMRouterBench

Setup: 4 independent Claude Code agents (claude-opus-5-5, effort high), same prompt, 60 min each (54 min used), apptainer
sandbox without /scratch, 1 GB200 + 32 threads each, dev job 123167. Agent data = fit+val (8,021 queries, 20 ~8B models,
15 benchmarks); search signal = 5-fold CV. Objective J = avg_acc + 0.5 * rare_recall@1 (rare = 1-3 models correct).
Hidden: ID test30 (3,446 q, 397 rare; paper split seed 42), leave-one-benchmark-out on test30, unseen flagship pool
(13 API models, 10 benchmarks, 3,738 test q). Audit: no network/pip calls, no hard-coded model/benchmark names,
protected files untouched.

## Hidden test, J (avg_acc / rare@1)
| router | CV J | ID | LODO (unseen benchmark) | flagship (unseen pool) |
|---|---|---|---|---|
| best single | .814 | .771 (.668/.207) | .771 (.668/.207) | .807 (.651/.311) |
| KNN k=40 | .835 | .846 (.703/.287) | .706 (.636/.141) | .869 (.669/.400) |
| KNN k=80 | .856 | .833 (.702/.262) | .712 (.644/.136) | .873 (.669/.406) |
| k-means K=32 (CV-best baseline) | .862 | .820 (.702/.237) | .743 (.659/.169) | .894 (.687/.413) |
| agent0 | .878 | **.856** (.713/.287) | **.802** (.681/.242) | **.903** (.685/.436) |
| agent1 | .873 | .849 (.707/.285) | .731 (.648/.166) | .891 (.681/.422) |
| agent2 | .877 | .843 (.707/.272) | .745 (.658/.174) | .899 (.683/.430) |
| agent3 | .862 | .841 (.707/.270) | .755 (.660/.191) | .890 (.685/.412) |
| oracle | | (.906/1) | | (.847/1) |

agent0 minus KNN80, dJ pp [95% CI, benchmark-stratified paired bootstrap]: ID +2.4 [-0.3,+5.1], LODO +9.0 [+6.0,+11.9],
flagship +3.1 [+0.5,+5.6]. Minus k-means K=32: ID +3.6 [+0.5,+6.4], LODO +5.9 [+2.9,+9.0], flagship +1.0 [-0.8,+2.6].
Flagship cost: agent0 $0.0327/query vs best single $0.0334 (+3.4 pp acc).

agent0 algorithm (`results/r1/agent0/submission/`): KNN on J's own per-query utility (macro weight + rare bonus
with derived exchange rate), shrunk toward a soft benchmark prior, a benchmark x predicted-difficulty kernel estimate
("in this benchmark, on queries this hard, who wins?"), and a novelty gate that falls back to the global macro utility.
Agents 0/1/2 independently converged on benchmark-scale, hardness-conditioned rare profiles; agent3 found them within
noise and submitted a novelty-gated KNN + k-means blend. Two agents (0, 3) built novelty gates; those carry the LODO gains.

Caveats: one run; rare subset is small (CI ~ +-4 pp); KNN40 equals agent0 on ID rare@1 (.287), so the ID rare-expert
gain is not established; single-solver recall stays ~.13. Agents knew the hidden test design and simulated it.
Harness flaw: the reprompt loop let agent1 end 140 near-empty turns (39M input tokens re-read).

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
