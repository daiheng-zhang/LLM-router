"""Wall-clock time of fitting and scoring agent2's router and its parts on one split (paper, implementation details).
usage: python a2_time.py OUT_DIR POOL SEED      -> prints one JSON line"""
import os, sys, json, time, numpy as np, pandas as pd, torch
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out, POOL, seed = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]; P = f'{AR}/hidden/pools'
sys.path[:0] = [f'{AR}/agent_base', f'{AR}/code']
from arlib import RouteData
import ablation_a2
EMB = dict(zip(pd.read_parquet(f'{P}/{POOL}_meta.parquet').prompt, np.load(f'{P}/{POOL}_emb_gte_prompt.npy')))
d = f'{out}/data/{POOL}/seed{seed}_split0.7'; tr, te = ([json.loads(l) for l in open(f'{d}/{f}.jsonl')] for f in ('train', 'test'))
M = sorted({m for it in tr for m in it['records']})
def data(items):
    q = [it['query'] for it in items]; E = np.stack([EMB[x] for x in q]).astype(np.float32)
    Y = np.array([[float(it['records'][m]) for m in M] for it in items], np.float32)
    return RouteData(M, E, q, q, [it['dataset'] for it in items], Y, np.zeros_like(Y))
dtr, dte = data(tr), data(te); res = dict(pool=POOL, seed=seed, n_train=len(tr), n_test=len(te), models=len(M), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
sync = lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None
for dev in (['cuda'] if torch.cuda.is_available() else []) + ['cpu']:
    for v in ('full', 'nca', 'mlp', 'knn'):
        fits, scores = [], []
        for rep in range(4 if dev == 'cuda' else 1):
            os.environ['A2_VARIANT'] = v; r = ablation_a2.Router(); sync(); t = time.time(); r.fit(dtr, dict(seed=rep, device=dev, n_threads=16)); sync(); fits.append(time.time() - t)
            t = time.time(); r.score(dte); sync(); scores.append(time.time() - t)
        res[f'{dev}.{v}'] = dict(fit_s=float(np.median(fits[1:] or fits)), score_ms_per_query=float(1000 * np.median(scores[1:] or scores) / len(te)), fits=fits)
res['params'] = dict(metric=int(dtr.emb.shape[1] * 128), mlp=int(dtr.emb.shape[1] * 1024 + 1024 + 1024 * len(M) + len(M)))
print(json.dumps(res)); json.dump(res, open(f'{out}/analysis/time.{POOL}.{seed}.json', 'w'))
