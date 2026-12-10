# r4 routers in LLMRouterBench's performance-cost setting (flagship pool: 13 models, 10 benchmarks)

Configurations = alpha 0 ... 1 in steps of 0.01. avproKtT = LLMRouterBench's Avengers-Pro, their code, K clusters, top_k T (alpha = its performance weight). Every other router is given the same cost knob, Avengers-Pro's balance score applied per query to the router's scores and to a nearest-neighbour cost forecast from the training data (`code/lrb_cost_compare.py`); alpha = 1 is the router as submitted. AvgAcc and total test cost are averaged over splits and router seeds, then: PerfGain = best AvgAcc over GPT-5; CostSave = saving of the cheapest configuration that is at least as accurate as GPT-5; Acc@B$ = best AvgAcc at no more than GPT-5's cost; ParetoDist = mean normalised L1 distance of the configurations to the Pareto frontier of all single models and all configurations in the table. 95% intervals: bootstrap over queries and router seeds. theta* and theta-dagger are picked on the test data, as the paper defines them.

Paper (5 seeds): GPT-5 65.96 at $125.60; Avengers-Pro PerfGain +4.0, CostSave +31.7, alpha=1: 68.58 at $132.98, alpha=0: 45.53 at $2.23; RouteLLM +2.6 / +11.4; GraphRouter +2.8 / -19.7.

## paper 5: best single = gpt-5, AvgAcc 65.95, cost $125.60

```
router             kind  seeds  AvgAcc a=1  $ a=1             PerfGain %                CostSave %                Acc@B$  ParetoDist  on frontier
r4a0          candidate      3       69.90  137.6  +6.00 [+4.84, +7.32]*  +38.77 [+29.37, +51.74]*  69.59 [67.96, 71.25]      0.0163            8
r4a1          candidate      3       69.49  132.2  +5.44 [+4.43, +6.61]*  +40.04 [+35.38, +45.53]*  69.46 [67.84, 71.14]      0.0146           12
r4a2          candidate      3       69.61  135.3  +5.64 [+4.73, +6.85]*  +44.97 [+37.40, +49.12]*  69.66 [68.06, 71.41]      0.0113           33
r4a3          candidate      3       69.44  127.9  +5.30 [+4.15, +6.71]*  +39.85 [+32.91, +52.56]*  69.43 [67.78, 71.04]      0.0099           40
avpro64t1    their code      3       68.72  131.1  +4.20 [+2.80, +5.75]*  +36.16 [+26.14, +48.65]*  68.55 [66.96, 70.32]      0.0303            0
avpro64t3    their code      3       68.77  133.2  +4.29 [+2.96, +5.86]*  +35.35 [+26.22, +49.61]*  68.57 [66.96, 70.26]      0.0289            0
best_single    baseline      1       65.95  125.6  +0.34 [+0.24, +0.47]*     +2.30 [+1.94, +2.68]*  66.17 [64.46, 67.77]      0.1113            1
cluster64      baseline      3       68.99  132.1  +4.62 [+3.25, +6.24]*  +39.61 [+28.94, +51.96]*  68.86 [67.18, 70.59]      0.0218            7
dsroute1       baseline      1       69.00  137.1  +4.90 [+3.92, +6.04]*  +35.27 [+28.87, +41.08]*  69.18 [67.50, 70.84]      0.0311           15
knn80          baseline      1       68.91  137.8  +4.52 [+3.25, +6.13]*  +36.01 [+25.18, +50.23]*  68.86 [67.14, 70.51]      0.0274            1
knn160         baseline      1       69.05  137.2  +5.12 [+4.00, +6.33]*  +39.52 [+33.67, +45.34]*  69.32 [67.70, 70.96]      0.0287            2
logreg         baseline      1       69.87  133.4  +5.96 [+4.65, +7.30]*  +44.02 [+37.46, +52.28]*  69.76 [68.03, 71.45]      0.0079           31
logreg1        baseline      1       68.87  130.1  +4.50 [+3.09, +6.06]*  +40.00 [+30.40, +50.29]*  68.91 [67.17, 70.56]      0.0250            1
prev_agent     baseline      3       69.44  133.5  +5.32 [+4.21, +6.69]*  +36.33 [+26.69, +50.51]*  69.34 [67.74, 71.09]      0.0180            6
```

Frontier: 146 distinct points; single models on it: none.

Paired difference in CostSave (points), row - column:
```
router              avpro64t1              avpro64t3                 logreg                 knn160             prev_agent
r4a0    +2.61 [-6.10, +10.84]  +3.43 [-6.62, +10.86]  -5.25 [-13.59, +3.99]  -0.75 [-7.21, +10.44]   +2.44 [-7.05, +7.87]
r4a1    +3.87 [-5.39, +13.10]  +4.69 [-6.01, +12.51]   -3.98 [-9.52, +0.57]   +0.52 [-3.66, +5.43]  +3.71 [-8.63, +11.01]
r4a2    +8.80 [-1.59, +15.63]  +9.62 [-2.18, +16.04]   +0.95 [-6.82, +5.53]  +5.45 [+0.05, +9.43]*  +8.64 [-4.46, +13.53]
r4a3    +3.68 [-3.24, +13.47]  +4.50 [-2.95, +13.43]   -4.17 [-9.73, +5.37]  +0.33 [-4.51, +11.21]  +3.52 [-4.31, +12.28]
```

Paired difference in PerfGain (points), row - column:
```
router              avpro64t1              avpro64t3                logreg                 knn160            prev_agent
r4a0    +1.80 [+0.76, +2.66]*  +1.71 [+0.75, +2.60]*  +0.04 [-0.71, +0.78]  +0.88 [+0.11, +1.55]*  +0.68 [-0.09, +1.33]
r4a1    +1.24 [+0.25, +2.31]*  +1.15 [+0.17, +2.22]*  -0.52 [-1.24, +0.26]   +0.32 [-0.31, +0.95]  +0.12 [-0.63, +0.86]
r4a2    +1.44 [+0.48, +2.54]*  +1.35 [+0.38, +2.51]*  -0.32 [-0.99, +0.55]   +0.52 [-0.07, +1.20]  +0.32 [-0.37, +1.06]
r4a3    +1.10 [+0.20, +2.01]*  +1.01 [+0.12, +1.98]*  -0.66 [-1.44, +0.26]   +0.18 [-0.68, +1.06]  -0.02 [-0.95, +0.85]
```

Paired difference in Acc@B$ (points), row - column:
```
router              avpro64t1              avpro64t3                logreg                knn160            prev_agent
r4a0    +1.04 [+0.37, +1.62]*  +1.01 [+0.38, +1.67]*  -0.17 [-0.64, +0.37]  +0.27 [-0.21, +0.72]  +0.25 [-0.28, +0.75]
r4a1    +0.91 [+0.24, +1.52]*  +0.89 [+0.29, +1.55]*  -0.30 [-0.80, +0.25]  +0.14 [-0.27, +0.56]  +0.12 [-0.34, +0.62]
r4a2    +1.11 [+0.44, +1.76]*  +1.09 [+0.49, +1.78]*  -0.10 [-0.56, +0.47]  +0.34 [-0.06, +0.77]  +0.32 [-0.13, +0.83]
r4a3    +0.88 [+0.21, +1.43]*  +0.86 [+0.25, +1.46]*  -0.33 [-0.87, +0.24]  +0.11 [-0.48, +0.69]  +0.09 [-0.51, +0.69]
```

ParetoDist with S = the single models and the configurations of r4a2, knn160, avpro64t1 only (90 distinct frontier points). Frontier and normalisation are recomputed in every bootstrap draw; the last columns are paired differences, row - column:
```
router                  ParetoDist  on frontier                       - r4a2                     - knn160                  - avpro64t1
r4a2       0.0063 [0.0029, 0.0155]           67                               -0.0174 [-0.0252, -0.0064]*  -0.0173 [-0.0300, -0.0031]*
knn160     0.0237 [0.0155, 0.0356]            4  +0.0174 [+0.0064, +0.0252]*                                +0.0001 [-0.0136, +0.0145]
avpro64t1  0.0235 [0.0126, 0.0370]           20  +0.0173 [+0.0031, +0.0300]*   -0.0001 [-0.0145, +0.0136]                             
```

## fresh 10: best single = gpt-5, AvgAcc 65.59, cost $124.93

```
router             kind  seeds  AvgAcc a=1  $ a=1             PerfGain %                CostSave %                Acc@B$  ParetoDist  on frontier
r4a0          candidate      3       69.80  136.9  +6.46 [+5.38, +7.66]*  +41.45 [+34.35, +51.41]*  69.64 [68.14, 71.14]      0.0176            5
r4a1          candidate      3       69.59  131.1  +6.22 [+5.28, +7.38]*  +41.91 [+36.67, +51.31]*  69.63 [68.10, 71.18]      0.0100           37
r4a2          candidate      3       69.62  135.1  +6.18 [+5.19, +7.42]*  +44.04 [+40.43, +52.03]*  69.63 [68.17, 71.14]      0.0119           19
r4a3          candidate      3       69.28  127.7  +5.63 [+4.51, +6.91]*  +43.69 [+33.82, +50.50]*  69.23 [67.75, 70.78]      0.0127           28
avpro64t1    their code      3       68.89  130.4  +5.04 [+3.99, +6.22]*  +37.50 [+29.93, +48.06]*  68.74 [67.24, 70.20]      0.0340            0
avpro64t3    their code      3       69.04  129.9  +5.27 [+4.17, +6.49]*  +36.27 [+30.27, +47.48]*  68.93 [67.40, 70.45]      0.0323            0
best_single    baseline      1       65.59  124.9  +0.19 [+0.13, +0.30]*     +2.30 [+2.04, +6.00]*  65.71 [64.09, 67.21]      0.1148            1
cluster64      baseline      3       69.63  133.0  +6.17 [+5.07, +7.46]*  +42.33 [+35.39, +51.94]*  69.39 [67.86, 70.87]      0.0221            1
dsroute1       baseline      1       69.09  132.6  +5.63 [+4.68, +6.63]*  +36.33 [+32.79, +41.02]*  69.28 [67.74, 70.81]      0.0340           14
knn80          baseline      1       69.22  136.7  +5.55 [+4.28, +6.87]*  +39.99 [+33.43, +49.89]*  68.89 [67.42, 70.42]      0.0274            1
knn160         baseline      1       69.14  136.6  +5.49 [+4.54, +6.58]*  +40.75 [+35.07, +44.44]*  69.19 [67.67, 70.70]      0.0306            1
logreg         baseline      1       69.95  133.6  +6.70 [+5.55, +8.08]*  +46.71 [+39.01, +58.09]*  69.85 [68.37, 71.35]      0.0047           35
logreg1        baseline      1       69.31  128.6  +5.68 [+4.26, +7.16]*  +42.37 [+31.33, +53.28]*  69.23 [67.74, 70.63]      0.0202            1
prev_agent     baseline      3       69.44  133.0  +5.99 [+5.03, +7.16]*  +39.80 [+31.57, +49.49]*  69.51 [68.07, 71.01]      0.0208            5
```

Frontier: 137 distinct points; single models on it: none.

Paired difference in CostSave (points), row - column:
```
router               avpro64t1               avpro64t3                 logreg                  knn160              prev_agent
r4a0     +3.95 [-0.60, +10.24]   +5.18 [-0.05, +10.83]  -5.26 [-10.30, +0.03]    +0.70 [-3.50, +9.32]    +1.65 [-3.04, +7.87]
r4a1     +4.41 [-0.13, +10.92]  +5.64 [+0.14, +10.72]*   -4.80 [-9.22, +0.09]    +1.16 [-1.91, +9.69]    +2.11 [-3.19, +8.57]
r4a2    +6.54 [+1.91, +13.04]*  +7.77 [+2.35, +13.04]*   -2.67 [-7.83, +2.59]  +3.29 [+1.08, +10.01]*  +4.24 [+0.08, +10.89]*
r4a3     +6.19 [-1.69, +11.07]   +7.42 [-0.90, +11.30]  -3.02 [-11.23, +1.50]    +2.94 [-3.58, +8.52]    +3.89 [-3.57, +9.05]
```

Paired difference in PerfGain (points), row - column:
```
router              avpro64t1              avpro64t3                 logreg                 knn160            prev_agent
r4a0    +1.42 [+0.64, +2.25]*  +1.19 [+0.40, +1.98]*   -0.25 [-0.98, +0.49]  +0.97 [+0.25, +1.55]*  +0.47 [-0.29, +1.13]
r4a1    +1.18 [+0.47, +2.04]*  +0.95 [+0.19, +1.78]*   -0.49 [-1.24, +0.27]  +0.72 [+0.17, +1.28]*  +0.23 [-0.46, +0.86]
r4a2    +1.15 [+0.53, +2.00]*  +0.92 [+0.25, +1.78]*   -0.52 [-1.08, +0.20]  +0.69 [+0.20, +1.30]*  +0.19 [-0.43, +0.80]
r4a3     +0.59 [-0.12, +1.46]   +0.36 [-0.38, +1.15]  -1.08 [-1.92, -0.21]*   +0.13 [-0.67, +0.96]  -0.36 [-1.20, +0.43]
```

Paired difference in Acc@B$ (points), row - column:
```
router              avpro64t1              avpro64t3                 logreg                 knn160            prev_agent
r4a0    +0.89 [+0.36, +1.47]*  +0.71 [+0.16, +1.31]*   -0.21 [-0.72, +0.31]   +0.45 [-0.01, +0.91]  +0.12 [-0.36, +0.59]
r4a1    +0.89 [+0.36, +1.47]*  +0.70 [+0.14, +1.33]*   -0.22 [-0.70, +0.24]  +0.44 [+0.10, +0.88]*  +0.11 [-0.32, +0.54]
r4a2    +0.89 [+0.38, +1.51]*  +0.71 [+0.15, +1.36]*   -0.22 [-0.64, +0.23]  +0.45 [+0.11, +0.88]*  +0.12 [-0.31, +0.53]
r4a3    +0.49 [+0.01, +1.11]*   +0.31 [-0.22, +0.96]  -0.62 [-1.16, -0.02]*   +0.05 [-0.44, +0.69]  -0.28 [-0.86, +0.31]
```

ParetoDist with S = the single models and the configurations of r4a2, knn160, avpro64t1 only (99 distinct frontier points). Frontier and normalisation are recomputed in every bootstrap draw; the last columns are paired differences, row - column:
```
router                  ParetoDist  on frontier                       - r4a2                     - knn160                  - avpro64t1
r4a2       0.0027 [0.0012, 0.0148]           75                               -0.0179 [-0.0254, -0.0077]*  -0.0193 [-0.0301, -0.0052]*
knn160     0.0206 [0.0135, 0.0323]            5  +0.0179 [+0.0077, +0.0254]*                                -0.0014 [-0.0123, +0.0109]
avpro64t1  0.0220 [0.0127, 0.0351]           20  +0.0193 [+0.0052, +0.0301]*   +0.0014 [-0.0109, +0.0123]                             
```

## all 15: best single = gpt-5, AvgAcc 65.71, cost $125.16

```
router             kind  seeds  AvgAcc a=1  $ a=1             PerfGain %                CostSave %                Acc@B$  ParetoDist  on frontier
r4a0          candidate      3       69.84  137.1  +6.29 [+5.25, +7.43]*  +40.20 [+33.51, +50.33]*  69.62 [68.17, 71.03]      0.0164            5
r4a1          candidate      3       69.55  131.5  +5.95 [+5.05, +7.01]*  +40.28 [+36.91, +49.10]*  69.57 [68.11, 71.05]      0.0110           25
r4a2          candidate      3       69.62  135.2  +5.99 [+5.10, +7.12]*  +43.89 [+40.00, +50.46]*  69.64 [68.18, 71.07]      0.0112           25
r4a3          candidate      3       69.33  127.8  +5.52 [+4.43, +6.71]*  +42.62 [+34.14, +50.12]*  69.29 [67.89, 70.72]      0.0110           35
avpro64t1    their code      3       68.83  130.6  +4.76 [+3.69, +5.90]*  +37.28 [+30.00, +46.82]*  68.68 [67.24, 70.10]      0.0326            0
avpro64t3    their code      3       68.95  131.0  +4.94 [+3.89, +6.09]*  +36.46 [+29.67, +46.37]*  68.80 [67.31, 70.26]      0.0309            0
best_single    baseline      1       65.71  125.2  +0.24 [+0.18, +0.34]*     +2.30 [+2.03, +2.59]*  65.86 [64.34, 67.26]      0.1138            1
cluster64      baseline      3       69.42  132.7  +5.65 [+4.52, +6.85]*  +42.31 [+34.96, +50.30]*  69.21 [67.69, 70.61]      0.0215            2
dsroute1       baseline      1       69.06  134.1  +5.32 [+4.46, +6.34]*  +35.98 [+32.54, +40.53]*  69.20 [67.73, 70.69]      0.0326           16
knn80          baseline      1       69.12  137.0  +5.20 [+3.99, +6.55]*  +39.50 [+32.49, +48.92]*  68.86 [67.39, 70.32]      0.0269            1
knn160         baseline      1       69.11  136.8  +5.33 [+4.43, +6.36]*  +39.40 [+34.95, +44.21]*  69.21 [67.66, 70.65]      0.0294            2
logreg         baseline      1       69.93  133.5  +6.42 [+5.29, +7.72]*  +46.66 [+39.57, +53.25]*  69.86 [68.37, 71.23]      0.0050           41
logreg1        baseline      1       69.16  129.1  +5.26 [+3.97, +6.64]*  +42.37 [+32.28, +50.84]*  69.12 [67.62, 70.49]      0.0213            1
prev_agent     baseline      3       69.44  133.2  +5.71 [+4.79, +6.84]*  +39.29 [+30.79, +48.81]*  69.45 [68.07, 70.92]      0.0195            5
```

Frontier: 148 distinct points; single models on it: none.

Paired difference in CostSave (points), row - column:
```
router               avpro64t1               avpro64t3                 logreg                 knn160              prev_agent
r4a0      +2.92 [-1.40, +9.73]    +3.74 [-0.88, +9.66]  -6.46 [-9.85, -0.04]*   +0.80 [-3.40, +8.75]    +0.91 [-2.90, +7.33]
r4a1     +3.00 [-1.35, +10.18]    +3.82 [-1.48, +9.79]  -6.37 [-8.53, -0.79]*   +0.89 [-1.97, +7.34]    +0.99 [-3.53, +8.55]
r4a2    +6.61 [+2.05, +13.04]*  +7.43 [+2.05, +13.09]*   -2.77 [-5.56, +2.55]  +4.49 [+1.26, +9.68]*  +4.60 [+0.09, +11.33]*
r4a3     +5.33 [-1.16, +11.12]   +6.16 [-0.72, +11.28]   -4.04 [-9.00, +1.88]   +3.22 [-3.06, +8.42]    +3.33 [-2.95, +9.33]
```

Paired difference in PerfGain (points), row - column:
```
router              avpro64t1              avpro64t3                 logreg                 knn160            prev_agent
r4a0    +1.53 [+0.79, +2.25]*  +1.35 [+0.64, +2.00]*   -0.14 [-0.80, +0.51]  +0.96 [+0.29, +1.49]*  +0.58 [-0.11, +1.10]
r4a1    +1.19 [+0.49, +1.96]*  +1.01 [+0.29, +1.76]*   -0.47 [-1.12, +0.19]  +0.62 [+0.08, +1.11]*  +0.24 [-0.41, +0.80]
r4a2    +1.23 [+0.62, +2.09]*  +1.05 [+0.45, +1.87]*   -0.44 [-0.93, +0.20]  +0.66 [+0.23, +1.21]*  +0.28 [-0.26, +0.86]
r4a3    +0.76 [+0.11, +1.51]*   +0.58 [-0.06, +1.28]  -0.91 [-1.67, -0.12]*   +0.19 [-0.61, +0.98]  -0.19 [-1.06, +0.50]
```

Paired difference in Acc@B$ (points), row - column:
```
router              avpro64t1              avpro64t3                 logreg                 knn160            prev_agent
r4a0    +0.94 [+0.45, +1.44]*  +0.81 [+0.33, +1.31]*   -0.24 [-0.63, +0.26]  +0.41 [+0.02, +0.83]*  +0.16 [-0.25, +0.56]
r4a1    +0.89 [+0.38, +1.39]*  +0.77 [+0.27, +1.26]*   -0.29 [-0.69, +0.20]  +0.36 [+0.01, +0.72]*  +0.12 [-0.27, +0.50]
r4a2    +0.96 [+0.49, +1.50]*  +0.84 [+0.38, +1.37]*   -0.22 [-0.55, +0.25]  +0.43 [+0.14, +0.82]*  +0.19 [-0.17, +0.57]
r4a3    +0.61 [+0.16, +1.13]*  +0.49 [+0.04, +1.01]*  -0.57 [-1.02, -0.01]*   +0.08 [-0.41, +0.65]  -0.16 [-0.68, +0.35]
```

ParetoDist with S = the single models and the configurations of r4a2, knn160, avpro64t1 only (105 distinct frontier points). Frontier and normalisation are recomputed in every bootstrap draw; the last columns are paired differences, row - column:
```
router                  ParetoDist  on frontier                       - r4a2                     - knn160                  - avpro64t1
r4a2       0.0039 [0.0014, 0.0132]           76                               -0.0170 [-0.0246, -0.0086]*  -0.0183 [-0.0292, -0.0070]*
knn160     0.0209 [0.0142, 0.0318]            6  +0.0170 [+0.0086, +0.0246]*                                -0.0013 [-0.0117, +0.0109]
avpro64t1  0.0222 [0.0131, 0.0336]           24  +0.0183 [+0.0070, +0.0292]*   +0.0013 [-0.0109, +0.0117]                             
```

## Checks

- alpha = 1 against the final scoring (`compare.md` runs, 360 router x seed x split files): largest difference in AvgAcc 0.000 points, in cost $0.000; best_single 0.00; cluster64 0.00; dsroute1 0.00; knn80 0.00; knn160 0.00; logreg 0.00; logreg1 0.00; prev_agent 0.00; r4a0 0.00; r4a1 0.00; r4a2 0.00; r4a3 0.00 (routers trained by gradient descent are refitted here, so they need not match exactly).
- Avengers-Pro: offline accuracy and cost against their own `evaluate_routing()` at alpha = 0, 0.5, 0.8, 1 (360 checks): largest difference 0.0000 points, $0.0000.

