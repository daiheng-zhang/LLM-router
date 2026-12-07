"""Job list for node_lrb.sh: final scoring of a search round inside LLMRouterBench's pipeline, on both pools, the paper's 5
splits and 10 fresh ones (seeds 1-10 of the same split function).
usage: python lrb_jobs.py ROUND N_AGENTS > JOBS      e.g. r4 4: results/r4/agent0..3/submission/router.py as r4a0..3
Lines: POOL METHOD[:router.py] SEEDS [LRB_ENV]. The candidates, LLMRouterBench's Avengers (K = 30, 32, 64), the k-means
baselines and prev_agent get router seeds 0-2; the deterministic baselines run once."""
import sys
B = 'code/baselines'; PAPER = '42,999,2024,2025,3407'; FRESH = ','.join(str(s) for s in range(1, 11))
BASE = {'best_single': ('best_single', ''), 'dsroute1': ('dsroute', 'DS_C=1'), 'dsroute10': ('dsroute', 'DS_C=10'),
        'logreg': ('logreg', 'LR_C=0.3'), 'logreg1': ('logreg', 'LR_C=1'), 'logreg3': ('logreg', 'LR_C=3'),
        **{f'knn{k}': ('knn', f'KNN_K={k}') for k in (10, 20, 40, 80, 160)},
        **{f'cluster{k}': ('cluster', f'CL_K={k}') for k in (16, 30, 32, 64, 128)}, 'prev_agent': ('prev_agent', '')}
rnd, n = sys.argv[1], int(sys.argv[2]); SEEDED = (f'{rnd}a', 'avengers', 'cluster', 'prev_agent')
M = [(f'{rnd}a{i}:results/{rnd}/agent{i}/submission/router.py', '') for i in range(n)] + [(f'avengers{K}', '') for K in (30, 32, 64)] \
    + [(f'{name}:{B}/{f}.py', e) for name, (f, e) in BASE.items()]
jobs = [(m, ','.join(x for x in (e, f'LRB_RSEED={r}' if r else '') if x)) for r in range(3) for m, e in M if r == 0 or m.startswith(SEEDED)]
for seeds in (PAPER, FRESH):
    for pool in ('small', 'flagship'):
        for m, e in jobs: print(pool, m, seeds, e)
