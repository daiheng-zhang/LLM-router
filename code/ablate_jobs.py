"""Job list for the ablation / robustness study of the r3 agent3 router -> hidden/evals/ablate/jobs.json (see ablate.py).
Groups: abl (components), post (benchmark-posterior source), sweep (one hyper-parameter at a time), seed (ctx seed),
pert (all hyper-parameters jittered x[0.5, 2] at once), fresh (10 new 70/30 splits, with every baseline and the other
r3 agents), frac (less training data), lodo / lodoall (leave one benchmark out), half (random half of the model pool).

Run (needs the hidden pools; the node scripts run inside the container):
  python code/paper_splits.py; PS_TAG=fresh PS_SEEDS=1,2,3,4,5,6,7,8,9,10 python code/paper_splits.py
  bash code/node_paper_protocol.sh hidden/evals/paper r3a3=results/r3/agent3/submission/router.py \
      best_single=code/baselines/best_single.py knn80=code/baselines/knn.py:KNN_K=80 cluster32=code/baselines/cluster.py:CL_K=32 \
      dsroute10=code/baselines/dsroute.py:DS_C=10 ...   # every name in ablate_report.BASES (logreg = LR_C=0.3)
  python code/ablate_jobs.py
  bash code/node_ablate.sh hidden/evals/ablate/jobs.json hidden/evals/ablate hidden/evals/ablate/jobs.names
  python code/ablate_report.py"""
import os, sys, json, numpy as np
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = 'code/r3a3_variants.py'; B = 'code/baselines'; J = {}
FULL = [[80, 20, 0, 0], [80, 20, 1, 0], [80, 20, 1, 1]]
cfg = lambda k=80, k2=20: [[k, k2, uc, ua] for _, _, uc, ua in FULL]


def add(group, name, kw=None, router=V, **f):
    J[f'{group}.{name}'] = dict(group=group, router=router, kw=kw or {}, **f)


BASE = {'best_single': ('best_single', {}), 'dsroute1': ('dsroute', {'DS_C': 1}), 'dsroute10': ('dsroute', {'DS_C': 10}),
        'logreg': ('logreg', {'LR_C': 0.3}), 'logreg1': ('logreg', {'LR_C': 1}),
        **{f'knn{k}': ('knn', {'KNN_K': k}) for k in (20, 40, 80, 160)},
        **{f'cluster{k}': ('cluster', {'CL_K': k}) for k in (8, 16, 32, 64, 128)}}
base = lambda group, names, **f: [add(group, n, router=f'{B}/{BASE[n][0]}.py', env=BASE[n][1], **f) for n in names]

ABL = {'full': {}, 'dcr_only': dict(w_cluster=0), 'cluster_only': dict(w_cluster=1.0),
       'h': dict(configs=[[80, 20, 0, 0]]), 'hc': dict(configs=[[80, 20, 1, 0]]), 'hca': dict(configs=[[80, 20, 1, 1]]),
       'ha': dict(configs=[[80, 20, 0, 1]]), 'h+hc': dict(configs=FULL[:2]),
       'dcr_h': dict(configs=[[80, 20, 0, 0]], w_cluster=0), 'dcr_hc': dict(configs=[[80, 20, 1, 0]], w_cluster=0),
       'dcr_hca': dict(configs=[[80, 20, 1, 1]], w_cluster=0),
       'no_h': dict(no_h=True), 'prior+cluster': dict(no_h=True, configs=[[80, 20, 0, 0]]),
       'prior_only': dict(no_h=True, configs=[[80, 20, 0, 0]], w_cluster=0),
       'pooled_slopes': dict(l2=1e4, l2c=1e4), 'free_slopes': dict(l2=1e-4, l2c=1e-4)}
for n, kw in ABL.items(): add('abl', n, kw)
for n, kw in {'emb': dict(post='emb'), 'text': dict(post='tfidf_text'), 'single': dict(post='single'),
              'emb_dcr': dict(post='emb', w_cluster=0), 'text_dcr': dict(post='tfidf_text', w_cluster=0),
              'single_dcr': dict(post='single', w_cluster=0)}.items(): add('post', n, kw)
for k in (20, 40, 160, 320): add('sweep', f'k{k}', dict(configs=cfg(k=k)))
for k2 in (5, 10, 40, 80): add('sweep', f'k2_{k2}', dict(configs=cfg(k2=k2)))
for p, vals in dict(C=(1, 100), n_clusters=(16, 64, 128), w_cluster=(0.25, 0.75), n_km=(1, 8), l2=(0.1, 10), l2c=(0.1, 10),
                    alpha=(0.25, 4)).items():
    for v in vals: add('sweep', f'{p}{v}', {p: v})
for s in (1, 2, 3, 4): add('seed', f's{s}', seed=s)
rng = np.random.RandomState(0)
for i in range(30):
    f = np.exp(rng.uniform(np.log(0.5), np.log(2), 9))
    add('pert', f'{i:02d}', dict(configs=cfg(int(round(80 * f[0])), int(round(20 * f[1]))), C=round(10 * f[2], 3),
                                  n_clusters=int(round(32 * f[3])), n_km=max(1, int(round(4 * f[4]))),
                                  w_cluster=round(float(np.clip(0.5 * f[5], 0.1, 0.9)), 3), l2=round(f[6], 3), l2c=round(f[7], 3),
                                  alpha=round(f[8], 3)))
for n in ('full', 'dcr_only', 'cluster_only'): add('fresh', n, ABL[n], splits='fresh')
add('fresh', 'post_emb', dict(post='emb'), splits='fresh')
for a in (0, 1, 2):   # the other r3 agents, where their submissions are present
    if os.path.exists(f'{AR}/results/r3/agent{a}/submission/router.py'):
        add('fresh', f'r3a{a}', router=f'results/r3/agent{a}/submission/router.py', splits='fresh')
base('fresh', [n for n in BASE if n not in ('cluster8', 'knn20')], splits='fresh')
for fr in (0.5, 0.25, 0.1):
    for n in ('full', 'dcr_only', 'cluster_only'): add(f'frac{fr}', n, ABL[n], train_frac=fr)
    base(f'frac{fr}', ['best_single', 'dsroute1', 'dsroute10', 'knn20', 'knn40', 'knn80', 'cluster8', 'cluster16', 'cluster32', 'cluster64'], train_frac=fr)
for n in ('full', 'dcr_only', 'cluster_only'): add('lodo', n, ABL[n], lodo=True)
add('lodo', 'post_emb', dict(post='emb'), lodo=True); add('lodo', 'post_single', dict(post='single'), lodo=True)
base('lodo', ['best_single', 'dsroute10', 'knn80', 'cluster32', 'cluster64'], lodo=True)
for g in [n for n in list(J) if J[n]['group'] == 'lodo']:   # same routers, no split: all queries of the held-out benchmark
    J[g.replace('lodo.', 'lodoall.')] = dict(J[g], group='lodoall', lodo='all')
for ms in range(5):   # random half of each model pool
    for n in ('full', 'dcr_only', 'cluster_only'): add(f'half{ms}', n, ABL[n], models=dict(seed=ms))
    base(f'half{ms}', ['best_single', 'dsroute1', 'dsroute10', 'knn80', 'cluster16', 'cluster32', 'cluster64'], models=dict(seed=ms))
out = sys.argv[1] if len(sys.argv) > 1 else f'{AR}/hidden/evals/ablate/jobs.json'
os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(J, open(out, 'w'), indent=1)
# longest first: lodo (25 fits), fresh (20 fits), then the rest
order = sorted(J, key=lambda n: (0 if n == 'abl.full' else 1 if J[n]['group'].startswith('lodo') else 2 if J[n]['group'] == 'fresh' else 3))
open(out.replace('.json', '.names'), 'w').write('\n'.join(order) + '\n'); print(len(J), 'jobs ->', out)
