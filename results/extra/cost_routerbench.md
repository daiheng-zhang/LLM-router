# Performance-cost setting on the routerbench pool (11 models, 7 benchmarks), candidates a2*

Configurations = alpha 0 ... 1 in steps of 0.01. avproKtT = LLMRouterBench's Avengers-Pro, their code, K clusters, top_k T (alpha = its performance weight). Every other router is given the same cost knob, Avengers-Pro's balance score applied per query to the router's scores and to a nearest-neighbour cost forecast from the training data (`code/lrb_cost_compare.py`); alpha = 1 is the router as submitted. AvgAcc and total test cost are averaged over splits and router seeds, then: PerfGain = best AvgAcc over the best single model; CostSave = saving of the cheapest configuration that is at least as accurate as the best single model; Acc@B$ = best AvgAcc at no more than the cost of the best single model; ParetoDist = mean normalised L1 distance of the configurations to the Pareto frontier of all single models and all configurations in the table. 95% intervals: bootstrap over queries and router seeds. theta* and theta-dagger are picked on the test data, as the paper defines them.

## paper 5: best single = gpt-4-1106-preview, AvgAcc 80.13, cost $34.02

```
router            kind  seeds  AvgAcc a=1  $ a=1             PerfGain %                               CostSave %                Acc@B$  ParetoDist  on frontier
a2full       candidate      3       80.31   24.5   +0.23 [-0.15, +0.65]  +30.01 [+28.06, +38.24]* (86% of draws)  80.31 [78.91, 81.67]      0.0015           69
a2nca        candidate      3       80.21   24.6   +0.11 [-0.32, +0.55]  +28.26 [+27.53, +35.61]* (69% of draws)  80.21 [78.84, 81.55]      0.0126            1
a2ncabce     candidate      3       79.93   25.0   -0.25 [-0.68, +0.14]                                      n/a  79.93 [78.52, 81.30]      0.0084           17
best_single   baseline      1       80.13   34.0   +0.00 [+0.00, +0.00]      +0.00 [-0.00, +0.00] (99% of draws)  80.13 [78.02, 81.41]      0.0847            6
cluster64     baseline      3       80.11   29.1   -0.01 [-0.38, +0.29]                                      n/a  80.12 [78.75, 81.52]      0.0155            8
dsroute1      baseline      1       80.18   29.6  +0.13 [+0.05, +0.38]*                 +16.97 [+16.20, +19.78]*  80.23 [78.88, 81.61]      0.0217           13
knn80         baseline      1       79.65   26.6  -0.59 [-1.20, -0.02]*                                      n/a  79.65 [78.20, 81.04]      0.0133            6
knn160        baseline      1       80.26   27.3   +0.17 [-0.28, +0.65]  +19.78 [+19.51, +31.35]* (77% of draws)  80.26 [78.90, 81.62]      0.0079           20
logreg        baseline      1       80.11   25.6   +0.02 [-0.31, +0.35]  +27.28 [+25.69, +34.76]* (57% of draws)  80.15 [78.75, 81.54]      0.0075            8
logreg1       baseline      1       79.37   24.2  -0.95 [-1.70, -0.28]*                                      n/a  79.37 [78.03, 80.76]      0.0175            8
```

Frontier: 153 distinct points; single models on it: none.

Paired difference in CostSave (points), row - column:
```
router                                 logreg                                  knn160
a2full    +2.73 [-3.05, +9.16] (54% of draws)  +10.24 [+0.61, +13.09]* (70% of draws)
a2nca     +0.97 [-5.68, +7.09] (45% of draws)    +8.48 [-1.34, +11.95] (59% of draws)
a2ncabce                                  n/a                                     n/a
```

Paired difference in PerfGain (points), row - column:
```
router                  logreg                knn160
a2full    +0.21 [-0.15, +0.57]  +0.07 [-0.32, +0.48]
a2nca     +0.09 [-0.33, +0.56]  -0.06 [-0.47, +0.37]
a2ncabce  -0.27 [-0.80, +0.22]  -0.41 [-1.00, +0.11]
```

Paired difference in Acc@B$ (points), row - column:
```
router                  logreg                knn160
a2full    +0.17 [-0.12, +0.46]  +0.05 [-0.26, +0.38]
a2nca     +0.07 [-0.27, +0.45]  -0.05 [-0.38, +0.30]
a2ncabce  -0.21 [-0.64, +0.17]  -0.33 [-0.80, +0.09]
```

## fresh 10: best single = gpt-4-1106-preview, AvgAcc 79.49, cost $33.98

```
router            kind  seeds  AvgAcc a=1  $ a=1             PerfGain %                               CostSave %                Acc@B$  ParetoDist  on frontier
a2full       candidate      3       79.61   24.7   +0.16 [-0.06, +0.44]  +31.64 [+28.51, +37.10]* (91% of draws)  79.62 [78.29, 80.95]      0.0024           62
a2nca        candidate      3       79.56   24.8   +0.10 [-0.16, +0.38]  +30.00 [+27.14, +35.64]* (78% of draws)  79.57 [78.24, 80.93]      0.0119            2
a2ncabce     candidate      3       79.50   25.1   +0.01 [-0.38, +0.31]  +26.26 [+25.94, +31.57]* (54% of draws)  79.50 [78.19, 80.78]      0.0084           17
best_single   baseline      1       79.49   34.0   +0.00 [+0.00, +0.00]      +0.00 [-0.00, +0.00] (98% of draws)  79.49 [78.06, 80.82]      0.0885            2
cluster64     baseline      3       79.48   28.9   -0.01 [-0.35, +0.29]                                      n/a  79.48 [78.09, 80.85]      0.0155           12
dsroute1      baseline      1       79.56   28.5  +0.09 [+0.01, +0.41]*  +17.11 [+16.38, +22.36]* (99% of draws)  79.56 [78.26, 80.92]      0.0224           13
knn80         baseline      1       79.22   26.2   -0.34 [-0.89, +0.14]                                      n/a  79.22 [77.79, 80.57]      0.0142            9
knn160        baseline      1       79.47   26.5   -0.02 [-0.45, +0.39]                                      n/a  79.47 [78.04, 80.84]      0.0096            4
logreg        baseline      1       79.41   25.6   -0.11 [-0.45, +0.22]                                      n/a  79.41 [78.07, 80.78]      0.0079           11
logreg1       baseline      1       78.75   24.3  -0.93 [-1.47, -0.42]*                                      n/a  78.75 [77.46, 80.07]      0.0148           13
```

Frontier: 146 distinct points; single models on it: mistral-7b-chat.

Paired difference in CostSave (points), row - column:
```
router    logreg  knn160
a2full       n/a     n/a
a2nca        n/a     n/a
a2ncabce     n/a     n/a
```

Paired difference in PerfGain (points), row - column:
```
router                   logreg                knn160
a2full    +0.26 [+0.02, +0.57]*  +0.18 [-0.13, +0.59]
a2nca      +0.20 [-0.11, +0.55]  +0.12 [-0.22, +0.52]
a2ncabce   +0.12 [-0.33, +0.50]  +0.04 [-0.39, +0.46]
```

Paired difference in Acc@B$ (points), row - column:
```
router                   logreg                knn160
a2full    +0.21 [+0.02, +0.45]*  +0.14 [-0.11, +0.47]
a2nca      +0.16 [-0.09, +0.44]  +0.10 [-0.18, +0.41]
a2ncabce   +0.09 [-0.26, +0.40]  +0.03 [-0.31, +0.36]
```

## all 15: best single = gpt-4-1106-preview, AvgAcc 79.70, cost $33.99

```
router            kind  seeds  AvgAcc a=1  $ a=1             PerfGain %                               CostSave %                Acc@B$  ParetoDist  on frontier
a2full       candidate      3       79.84   24.6   +0.17 [-0.07, +0.44]  +31.03 [+27.77, +37.18]* (92% of draws)  79.84 [78.57, 81.10]      0.0017           73
a2nca        candidate      3       79.78   24.7   +0.10 [-0.16, +0.40]  +28.38 [+27.16, +35.07]* (76% of draws)  79.78 [78.52, 81.03]      0.0118            1
a2ncabce     candidate      3       79.64   25.0   -0.07 [-0.45, +0.21]                                      n/a  79.64 [78.38, 80.91]      0.0080           18
best_single   baseline      1       79.70   34.0   +0.00 [+0.00, +0.00]      +0.00 [-0.00, +0.00] (98% of draws)  79.70 [78.29, 80.92]      0.0842            4
cluster64     baseline      3       79.69   29.0   -0.01 [-0.32, +0.26]                                      n/a  79.69 [78.40, 80.98]      0.0144            8
dsroute1      baseline      1       79.77   28.9  +0.10 [+0.03, +0.31]*                 +16.82 [+16.32, +19.42]*  79.78 [78.55, 81.03]      0.0202           14
knn80         baseline      1       79.36   26.3   -0.43 [-0.95, +0.02]                                      n/a  79.36 [78.09, 80.63]      0.0135            8
knn160        baseline      1       79.73   26.8   +0.04 [-0.33, +0.42]  +21.19 [+20.92, +31.93]* (57% of draws)  79.73 [78.42, 81.04]      0.0083            6
logreg        baseline      1       79.64   25.6   -0.08 [-0.38, +0.23]                                      n/a  79.64 [78.41, 80.92]      0.0072           10
logreg1       baseline      1       78.96   24.3  -0.94 [-1.46, -0.43]*                                      n/a  78.96 [77.78, 80.15]      0.0157           10
```

Frontier: 143 distinct points; single models on it: none.

Paired difference in CostSave (points), row - column:
```
router    logreg                                 knn160
a2full       n/a  +9.84 [+1.65, +11.92]* (56% of draws)
a2nca        n/a   +7.19 [-1.31, +11.40] (50% of draws)
a2ncabce     n/a                                    n/a
```

Paired difference in PerfGain (points), row - column:
```
router                   logreg                knn160
a2full    +0.25 [+0.01, +0.53]*  +0.13 [-0.17, +0.48]
a2nca      +0.18 [-0.12, +0.50]  +0.06 [-0.26, +0.41]
a2ncabce   +0.00 [-0.42, +0.39]  -0.11 [-0.54, +0.30]
```

Paired difference in Acc@B$ (points), row - column:
```
router                   logreg                knn160
a2full    +0.20 [+0.00, +0.42]*  +0.11 [-0.13, +0.38]
a2nca      +0.14 [-0.10, +0.40]  +0.05 [-0.21, +0.33]
a2ncabce   +0.00 [-0.34, +0.31]  -0.09 [-0.43, +0.24]
```

## Checks

- alpha = 1 against the final scoring (`compare.md` runs, 270 router x seed x split files): largest difference in AvgAcc 0.002 points, in cost $0.008; a2full 0.00; a2nca 0.00; a2ncabce 0.00; best_single 0.00; cluster64 0.00; dsroute1 0.00; knn80 0.00; knn160 0.00; logreg 0.00; logreg1 0.00 (routers trained by gradient descent are refitted here, so they need not match exactly).

