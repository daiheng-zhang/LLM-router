"""Job list for node_lrb.sh: agent3's router, LLMRouterBench's own Avengers router (K = 30, 32, 64) and our simple
baselines, on the paper's 5 splits and on 10 fresh splits (seeds 1-10 of the same split function), both pools.
usage: python emb_jobs.py > JOBS_FILE"""
B = 'code/baselines'; PAPER = '42,999,2024,2025,3407'; FRESH = ','.join(str(s) for s in range(1, 11))
BASE = {'best_single': ('best_single', ''), 'dsroute1': ('dsroute', 'DS_C=1'), 'dsroute10': ('dsroute', 'DS_C=10'),
        'logreg': ('logreg', 'LR_C=0.3'), 'logreg1': ('logreg', 'LR_C=1'), 'logreg3': ('logreg', 'LR_C=3'),
        **{f'knn{k}': ('knn', f'KNN_K={k}') for k in (10, 20, 40, 80, 160)},
        **{f'cluster{k}': ('cluster', f'CL_K={k}') for k in (16, 30, 32, 64, 128)}}
M = [('agent3', '')] + [(f'avengers{K}', '') for K in (30, 32, 64)] + [(f'{n}:{B}/{f}.py', e) for n, (f, e) in BASE.items()]
for seeds in (PAPER, FRESH):
    for pool in ('small', 'flagship'):
        for m, e in M: print(pool, m, seeds, e)
