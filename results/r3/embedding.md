# r3 agent3 router under the paper's embedding, run inside LLMRouterBench's own pipeline (hidden pools)

The LLMRouterBench paper embeds the full prompt with gte-Qwen2-7B-instruct; our search and all earlier scoring used Qwen3-Embedding-4B of the question text. Here every number comes from LLMRouterBench's code, unchanged: its adaptor writes the data and the 70/30 split (`avengerspro_adaptor`), and the main program of its `simple_cluster_router.py` loads them, routes the test queries and scores them. avengersK rows are its Avengers router as is (shipped small-model config, K clusters). agent3's submitted router and our simple baselines are plugged into the same program by replacing two methods (model building and the per-query choice; `code/lrb_pipeline.py`). Its embedding API is not reachable from here, so the embeddings are computed locally (`code/embed_alt.py`) and passed through its embedding cache. Four embeddings: q3 = Qwen3-Embedding-4B, gte = gte-Qwen2-7B-instruct; query = question text, prompt = full prompt. gte_prompt is the paper's setting. agent3 was designed on q3_query and is not changed. AvgAcc in %, 70/30 splits: the paper's 5 seeds, and those plus 10 fresh ones (seeds 1-10).

## Summary: agent3 against the best of our simple baselines under each embedding
```
    pool  embedding  agent3 (5 seeds) best baseline (5 seeds) agent3 - best (5 seeds) CI>0 vs (5 seeds)  agent3 (15 splits) best baseline (15 splits) agent3 - best (15 splits) CI>0 vs (15 splits) splits won vs best
   small   q3_query             72.72         dsroute10 71.97   +0.75 [+0.07, +1.41]*             16/16               72.62           cluster64 72.25      +0.37 [-0.15, +0.88]               14/16              12/15
   small  q3_prompt             72.68         dsroute10 71.94   +0.74 [+0.05, +1.51]*             16/16               72.67           dsroute10 72.22      +0.45 [-0.11, +0.98]               15/16              13/15
   small  gte_query             72.43          dsroute1 72.00    +0.42 [-0.31, +1.20]             14/16               72.53            dsroute1 72.14      +0.39 [-0.15, +1.03]               14/16              11/15
   small gte_prompt             72.57         cluster64 72.42    +0.15 [-0.51, +0.72]              7/16               72.72              knn160 72.53      +0.19 [-0.34, +0.71]               10/16              10/15
flagship   q3_query             69.57         cluster30 69.17   +0.40 [+0.08, +0.74]*             16/16               69.72           cluster30 69.32     +0.40 [+0.19, +0.62]*               16/16              15/15
flagship  q3_prompt             69.42         cluster30 69.13    +0.29 [-0.05, +0.62]             13/16               69.56              knn160 69.44      +0.11 [-0.26, +0.55]               12/16               9/15
flagship  gte_query             69.19            knn160 69.31    -0.12 [-0.57, +0.33]              9/16               69.35              knn160 69.41      -0.06 [-0.38, +0.26]               12/16               8/15
flagship gte_prompt             69.38            logreg 69.80    -0.42 [-0.99, +0.15]              7/16               69.45              logreg 69.89      -0.44 [-0.95, +0.06]                9/16               3/15
```
best baseline = highest AvgAcc among our 16 simple baselines under that embedding, chosen after the fact; CI>0 vs = baselines agent3 is above with the interval excluding 0.

## small pool (20 small models, 15 benchmarks): AvgAcc on the paper's 5 seeds
```
             q3_query  q3_prompt  gte_query  gte_prompt
agent3          72.72      72.68      72.43       72.57
best_single     68.01      68.01      68.01       68.01
cluster16       71.80      70.91      70.11       72.17
cluster30       71.14      71.13      71.11       72.05
cluster32       71.33      71.46      70.95       72.24
cluster64       71.69      71.19      71.39       72.42
cluster128      71.03      71.15      71.57       71.76
dsroute1        71.64      71.74      72.00       71.98
dsroute10       71.97      71.94      71.87       71.72
knn10           69.62      69.33      70.21       70.05
knn20           70.59      70.23      70.50       70.62
knn40           70.55      70.50      71.28       71.28
knn80           71.20      70.42      71.44       72.17
knn160          71.24      70.39      70.86       72.33
logreg          71.26      71.76      71.37       72.25
logreg1         70.59      71.24      70.91       72.35
logreg3         69.49      70.38      70.00       71.74
avengers30      69.95      69.82      71.04       72.01
avengers32      69.16      69.64      70.79       72.36
avengers64      70.38      70.40      70.51       72.25
```
Reported in the paper (gte_prompt, same 5 seeds): Avengers 71.94 | MODEL-SAT 71.88 | EmbedLLM 71.24 | GraphRouter 70.29 | RouterDC 61.33 | Best Single 68.01 | Dataset Oracle 73.10

## small pool (20 small models, 15 benchmarks): AvgAcc on all 15 splits
```
             q3_query  q3_prompt  gte_query  gte_prompt
agent3          72.62      72.67      72.53       72.72
best_single     68.79      68.79      68.79       68.79
cluster16       71.68      71.33      70.54       72.22
cluster30       71.37      71.44      71.27       72.18
cluster32       71.36      71.60      71.46       72.12
cluster64       72.25      71.73      71.48       72.33
cluster128      71.43      71.53      71.83       72.17
dsroute1        72.06      72.01      72.14       72.31
dsroute10       72.07      72.22      71.95       71.78
knn10           69.67      69.52      70.46       70.56
knn20           70.79      70.75      71.16       70.93
knn40           70.77      70.76      71.48       71.68
knn80           71.36      70.60      71.75       72.16
knn160          71.64      70.46      71.04       72.53
logreg          71.46      71.60      71.76       72.41
logreg1         70.82      70.98      71.50       72.42
logreg3         69.92      70.23      70.66       71.76
avengers30      70.07      69.73      71.10       72.09
avengers32      69.71      69.85      71.19       72.29
avengers64      70.39      70.43      71.07       72.22
```

## small pool: LLMRouterBench's own Avengers router in the paper's setting
```
                       router  gte_prompt, 5 seeds                      per seed agent3 - row (5 seeds)  gte_prompt, 15 splits agent3 - row (15 splits) splits won
avengers30 (their code, K=30)                72.01 71.44 70.86 72.78 72.59 72.39   +0.56 [-0.06, +1.10]                  72.09    +0.63 [+0.18, +1.04]*      12/15
avengers32 (their code, K=32)                72.36 70.60 72.02 73.76 72.42 72.99   +0.22 [-0.35, +0.77]                  72.29     +0.43 [-0.03, +0.85]      11/15
avengers64 (their code, K=64)                72.25 71.02 71.91 73.55 71.06 73.70   +0.33 [-0.45, +1.05]                  72.22     +0.49 [-0.06, +1.01]      12/15
```
The paper reports 71.94 for Avengers on the same 5 seeds. agent3 on them: 72.57.

## small pool: what changing the embedding does to a router (same router, 15 splits, paired)
```
   router  q3_prompt - q3_query  gte_query - q3_query gte_prompt - q3_query
   agent3  +0.05 [-0.33, +0.43]  -0.09 [-0.49, +0.35]  +0.10 [-0.33, +0.52]
cluster64 -0.51 [-0.90, -0.10]* -0.76 [-1.36, -0.20]*  +0.09 [-0.54, +0.77]
dsroute10  +0.15 [-0.17, +0.46]  -0.12 [-0.48, +0.24]  -0.29 [-0.67, +0.14]
    knn80 -0.76 [-1.46, -0.04]*  +0.39 [-0.23, +1.05] +0.80 [+0.02, +1.57]*
```

## flagship pool (13 flagship models, 10 benchmarks): AvgAcc on the paper's 5 seeds
```
             q3_query  q3_prompt  gte_query  gte_prompt
agent3          69.57      69.42      69.19       69.38
best_single     65.95      65.95      65.95       65.95
cluster16       68.81      68.82      68.91       69.04
cluster30       69.17      69.13      68.89       69.04
cluster32       68.82      68.62      68.38       68.67
cluster64       68.57      68.60      68.22       69.38
cluster128      67.66      67.75      68.06       69.34
dsroute1        68.70      68.90      68.81       69.00
dsroute10       68.69      68.94      68.78       68.91
knn10           66.37      65.97      67.18       66.64
knn20           67.54      66.54      67.88       67.82
knn40           67.72      68.07      68.12       68.54
knn80           68.01      68.40      68.93       68.97
knn160          68.51      68.85      69.31       69.12
logreg          68.16      68.54      68.98       69.80
logreg1         67.65      68.20      68.29       68.95
logreg3         66.91      67.28      67.21       67.59
avengers30      67.91      68.42      68.15       68.10
avengers32      68.35      68.31      68.21       68.10
avengers64      67.92      67.89      68.83       68.83
```
Reported in the paper (gte_prompt, same 5 seeds): Avengers-Pro (a=1) 68.58 | GraphRouter 67.79 | RouteLLM 67.67 | Best Single (GPT-5) 65.96 | Dataset Oracle 69.16

## flagship pool (13 flagship models, 10 benchmarks): AvgAcc on all 15 splits
```
             q3_query  q3_prompt  gte_query  gte_prompt
agent3          69.72      69.56      69.35       69.45
best_single     65.71      65.71      65.71       65.71
cluster16       68.99      68.91      68.91       69.01
cluster30       69.32      69.19      69.14       69.16
cluster32       69.18      69.11      68.89       69.23
cluster64       69.20      69.17      68.67       69.49
cluster128      68.39      68.37      68.61       69.40
dsroute1        68.77      68.97      68.82       69.07
dsroute10       68.75      68.97      68.80       68.89
knn10           66.74      66.45      67.23       67.03
knn20           68.07      67.59      67.91       68.12
knn40           68.56      69.06      68.74       68.87
knn80           68.82      69.25      69.28       69.09
knn160          68.95      69.44      69.41       69.20
logreg          68.49      68.85      69.21       69.89
logreg1         68.03      68.47      68.55       69.23
logreg3         67.05      67.54      67.35       67.96
avengers30      68.46      68.74      68.69       68.25
avengers32      68.66      68.63      68.69       68.35
avengers64      68.58      68.42      68.92       68.77
```

## flagship pool: LLMRouterBench's own Avengers router in the paper's setting
```
                       router  gte_prompt, 5 seeds                      per seed agent3 - row (5 seeds)  gte_prompt, 15 splits agent3 - row (15 splits) splits won
avengers30 (their code, K=30)                68.10 65.90 67.56 68.03 70.06 68.95  +1.28 [+0.67, +1.89]*                  68.25    +1.21 [+0.78, +1.65]*      15/15
avengers32 (their code, K=32)                68.10 66.43 67.10 67.90 70.09 68.98  +1.28 [+0.62, +1.96]*                  68.35    +1.10 [+0.68, +1.55]*      14/15
avengers64 (their code, K=64)                68.83 68.27 67.53 69.13 70.19 69.02   +0.55 [-0.06, +1.14]                  68.77    +0.68 [+0.15, +1.24]*      13/15
```
The paper reports 68.58 for Avengers-Pro (a=1) on the same 5 seeds. agent3 on them: 69.38.

## flagship pool: what changing the embedding does to a router (same router, 15 splits, paired)
```
   router  q3_prompt - q3_query  gte_query - q3_query gte_prompt - q3_query
   agent3  -0.16 [-0.36, +0.03] -0.37 [-0.69, -0.06]*  -0.27 [-0.69, +0.17]
cluster64  -0.03 [-0.38, +0.33] -0.53 [-0.90, -0.11]*  +0.29 [-0.16, +0.75]
dsroute10 +0.22 [+0.05, +0.40]*  +0.04 [-0.10, +0.19]  +0.14 [-0.14, +0.40]
    knn80  +0.43 [-0.02, +0.86]  +0.46 [-0.04, +0.96]  +0.27 [-0.27, +0.84]
```

