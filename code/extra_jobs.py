"""Job lists for the generalisation experiments (node_extra.sh -> node_lrb.sh): the 15 splits in three groups of five.
usage: python extra_jobs.py main > JOBS_MAIN      RouterBench under the paper's embedding: every row of the paper's main table
       python extra_jobs.py emb  > JOBS_EMB       all three pools, scored under each of the other embeddings: a shorter list
Lines: POOL METHOD[:router.py] SEEDS [LRB_ENV]. Seeded methods get router seeds 0-2, the deterministic ones run once.
DCR (run tag prev_agent) is left out on RouterBench because it needs completion-token counts, which that table does not have."""
import sys
B = 'code/baselines'; A = 'code/ablation_a2.py'; GROUPS = ('42,999,2024,2025,3407', '1,2,3,4,5', '6,7,8,9,10')
ONCE = [('best_single:%s/best_single.py' % B, '')] + [('knn%d:%s/knn.py' % (k, B), 'KNN_K=%d' % k) for k in (160, 10, 20, 40, 80)] \
    + [('logreg:%s/logreg.py' % B, 'LR_C=0.3'), ('logreg1:%s/logreg.py' % B, 'LR_C=1'), ('logreg3:%s/logreg.py' % B, 'LR_C=3'),
       ('dsroute1:%s/dsroute.py' % B, 'DS_C=1'), ('a2knn:%s' % A, 'A2_VARIANT=knn')]
SEEDED = [('a2%s:%s' % (v, A), 'A2_VARIANT=%s' % v) for v in ('full', 'nca', 'mlp', 'ncabce', 'ncainit')] \
    + [('cluster64:%s/cluster.py' % B, 'CL_K=64'), ('avengers64', '')]
MAIN_ONLY = [('avengers30', ''), ('cluster30:%s/cluster.py' % B, 'CL_K=30'), ('dsroute10:%s/dsroute.py' % B, 'DS_C=10')]


def lines(pool, seeded):
    for r in range(3):
        for m, e in (ONCE if r == 0 else []) + seeded:
            env = ','.join(x for x in (e, 'LRB_RSEED=%d' % r if r else '') if x)
            for g in GROUPS: print(pool, m, g, env)


if sys.argv[1] == 'main': lines('routerbench', SEEDED + MAIN_ONLY)
else:
    for pool in ('small', 'flagship', 'routerbench'): lines(pool, SEEDED)
