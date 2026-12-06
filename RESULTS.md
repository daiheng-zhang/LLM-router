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
