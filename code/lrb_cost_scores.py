"""Performance-cost setting (flagship pool; LRB_COST_POOL selects another one), step 1: fit a router on LLMRouterBench's train file and save its score matrix on
the test file, so that the cost trade-off can be swept afterwards without refitting (lrb_cost_compare.py).
usage: python lrb_cost_scores.py OUT_DIR prep SEED [SEED ...]                 -> OUT_DIR/cost/flagship.<seed>.test.npz
       python lrb_cost_scores.py OUT_DIR NAME:router.py SEED [SEED ...]       -> OUT_DIR/cost/flagship.<seed>.<NAME>[@r].S.npy
Data = the files their adaptor wrote for the final scoring (OUT_DIR/data/flagship/seed<seed>_split0.7), the router gets
exactly what lrb_pipeline.py gives it (same RouteData, same ctx; LRB_ENV / LRB_RSEED as there).
`prep` saves per split what every method shares: models, test scores Y, test cost in $ (their `usages[m]['cost']`, missing
= 0 as in their cost analysis), benchmark, an md5 of the query text, and a cost forecast CHAT[n, M] that uses training data
only: the mean $ cost of each model on the COST_K (50) nearest training queries (cosine, the paper's embedding)."""
import os, sys, json, hashlib, importlib.util, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = f'{AR}/hidden/pools'; TAG = os.environ.get('AR_EMB', 'gte_prompt'); POOL = os.environ.get('LRB_COST_POOL', 'flagship'); COST_K = 50
out, method, seeds = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3:]; os.makedirs(f'{out}/cost', exist_ok=True)
name, _, path = method.partition(':'); path = os.path.join(AR, path)
os.environ.update(dict(kv.split('=') for kv in os.environ.get('LRB_ENV', '').split(',') if kv)); RS = int(os.environ.get('LRB_RSEED', 0))
sys.path.insert(0, f'{AR}/agent_base')
from arlib import RouteData
EMB = dict(zip(pd.read_parquet(f'{P}/{POOL}_meta.parquet').prompt, np.load(f'{P}/{POOL}_emb_{TAG}.npy')))
num = lambda v: float(v) if isinstance(v, (int, float)) and v >= 0 else 0.0


def load(seed):
    d = f'{out}/data/{POOL}/seed{seed}_split0.7'; tr, te = ([json.loads(l) for l in open(f'{d}/{f}.jsonl')] for f in ('train', 'test'))
    M = sorted({m for it in tr for m in it['records']})                      # their available_models
    return tr, te, M


def data(items, M, labels):
    q = [it['query'] for it in items]; E = np.stack([EMB[x] for x in q]).astype(np.float32)
    if not labels: return RouteData(M, E, q, q)
    Y = np.array([[it['records'][m] for m in M] for it in items], np.float32)
    C = np.array([[it['usages'][m]['completion_tokens'] or 0 for m in M] for it in items], np.float32)
    return RouteData(M, E, q, q, [it['dataset'] for it in items], Y, C)


def dollars(items, M):
    return np.array([[num(((it.get('usages') or {}).get(m) or {}).get('cost')) for m in M] for it in items], np.float64)


for seed in seeds:
    if name == 'prep':
        res = f'{out}/cost/{POOL}.{seed}.test.npz'
        if os.path.exists(res): continue
        tr, te, M = load(seed); Etr = data(tr, M, False).emb; Ete = data(te, M, False).emb; Ctr = dollars(tr, M)
        nn = np.argsort(-(Ete @ Etr.T), axis=1, kind='stable')[:, :COST_K]
        np.savez_compressed(res + '.tmp.npz', models=np.array(M), Y=np.array([[num(it['records'].get(m)) for m in M] for it in te], np.float32),
                            cost=dollars(te, M), chat=Ctr[nn].mean(1), dataset=np.array([it['dataset'] for it in te]),
                            qhash=np.array([hashlib.md5(it['query'].encode()).hexdigest() for it in te]),
                            train_cost_mean=Ctr.mean(0), train_acc=np.array([[num(it['records'].get(m)) for m in M] for it in tr]).mean(0))
        os.replace(res + '.tmp.npz', res); print('prep', seed, len(tr), len(te), len(M), flush=True); continue
    res = f'{out}/cost/{POOL}.{seed}.{name}' + (f'@{RS}' if RS else '') + '.S.npy'
    if os.path.exists(res): continue
    tr, te, M = load(seed)
    spec = importlib.util.spec_from_file_location('router_mod', path); mod = importlib.util.module_from_spec(spec)
    if os.path.dirname(path) not in sys.path: sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod); r = mod.Router()
    import torch
    r.fit(data(tr, M, True), dict(seed=RS, device='cuda' if torch.cuda.is_available() else 'cpu', n_threads=int(os.environ.get('AR_THREADS', '16'))))
    S = np.asarray(r.score(data(te, M, False)), np.float64); assert S.shape == (len(te), len(M)) and np.isfinite(S).all()
    np.save(res + '.tmp.npy', S); os.replace(res + '.tmp.npy', res); print(name, seed, RS, S.shape, flush=True)
