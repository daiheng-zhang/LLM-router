# Small pool, the paper's 5 seeds: the four metrics of the paper's "Performance metrics on LLMRouterBench" figure

Embedding setting gte_prompt. "+" = the paper reports the peak score on the test set for these trained routers.

```
                router                           source  AvgAcc  Gain@R  Gain@B  Gap@O seeds
             RouterDC+                     paper figure   61.33   46.60   -8.80  33.30      
             EmbedLLM+                     paper figure   71.24   66.20    5.40  22.80      
          GraphRouter+                     paper figure   70.29   63.60    3.90  23.70      
            MODEL-SAT+                     paper figure   71.88   64.40    6.50  22.10      
              Avengers                     paper figure   71.94   64.60    6.70  22.00      
        Dataset Oracle                     paper figure   73.10   69.30    8.30  20.70      
     Random (expected) recomputed from their test files   48.23    3.18  -27.73  47.70      
Best single (Qwen3-8B) recomputed from their test files   68.01   57.83    0.00  26.12      
        Dataset Oracle recomputed from their test files   73.10   69.25    8.30  20.71      
                Oracle recomputed from their test files   91.65  112.79   40.27  -0.01      
            avengers30                       their code   72.01   64.58    6.72  21.92     3
            avengers32                       their code   72.18   65.04    6.96  21.74     3
            avengers64                       their code   71.99   64.95    6.71  21.90     3
           best_single            run in their pipeline   68.01   57.83    0.00  26.12     1
            cluster128            run in their pipeline   71.86   65.27    6.45  22.02     3
             cluster16            run in their pipeline   72.23   65.50    7.04  21.68     3
             cluster30            run in their pipeline   72.10   64.70    6.88  21.82     3
             cluster32            run in their pipeline   72.24   65.85    7.12  21.66     3
             cluster64            run in their pipeline   72.35   66.55    7.26  21.51     3
              dsroute1            run in their pipeline   71.98   65.42    6.60  21.96     1
             dsroute10            run in their pipeline   71.72   64.32    6.26  22.23     1
                 knn10            run in their pipeline   70.05   61.14    3.53  23.95     1
                knn160            run in their pipeline   72.33   65.88    7.25  21.54     1
                 knn20            run in their pipeline   70.62   61.20    4.49  23.39     1
                 knn40            run in their pipeline   71.28   63.24    5.52  22.65     1
                 knn80            run in their pipeline   72.17   65.37    7.01  21.69     1
                logreg            run in their pipeline   72.25   64.51    7.11  21.64     1
               logreg1            run in their pipeline   72.35   65.27    7.33  21.52     1
               logreg3            run in their pipeline   71.74   64.08    6.39  22.16     1
            prev_agent            run in their pipeline   72.53   65.97    7.57  21.35     3
                  r4a0            run in their pipeline   72.78   66.62    7.97  21.05     3
                  r4a1            run in their pipeline   72.97   67.52    8.24  20.84     3
                  r4a2            run in their pipeline   72.86   67.23    7.96  20.98     3
                  r4a3            run in their pipeline   72.95   67.27    8.20  20.84     3
```
