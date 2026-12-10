"""Paper analyses of agent2's router (results/r4/agent2/submission/router.py, here through ablation_a2.py) on LLMRouterBench's
split files (node_lrb.sh writes them). Estimators: knn = 160 nearest neighbours in the raw embedding, mlp, nca = neighbours in
the space trained with the routing loss, ncabce = the same space trained with BCE, full = the submitted average; with
A2_SET=logreg only per-model logistic regression (LR_C, default 1).
usage: python a2_analysis.py OUT_DIR MODE POOL SEED [SEED ...]        LRB_RSEED=r router seed (default 0)
  nn    per split: accuracy, Brier score and AUC of every estimate, accuracy by number of correct models, share of non-modal
        picks; for the three neighbourhoods: same-benchmark share, overlap with the raw one, Jaccard of the correct-model sets
        and transfer precision (a model that solves the neighbour also solves the query).
  frac  per split: the estimators fitted on nested stratified fractions of the training file (A2_FRACS, default .125,.25,.5,1)
  lobo  leave one benchmark out: fit on the other benchmarks of the pool (union of the first SEED's two files), route the held-out one
-> OUT_DIR/analysis/<mode>.<pool>.<seed>[@r][.logreg].json"""
import os, sys, json, numpy as np, pandas as pd, torch
from scipy.stats import rankdata
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = f'{AR}/hidden/pools'; TAG = os.environ.get('AR_EMB', 'gte_prompt'); SET = os.environ.get('A2_SET', 'a2')
out, mode, POOL, seeds = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
RS = int(os.environ.get('LRB_RSEED', 0)); os.makedirs(f'{out}/analysis', exist_ok=True)
sys.path[:0] = [f'{AR}/agent_base', f'{AR}/code', f'{AR}/code/baselines']
from arlib import RouteData, rank_from_scores
import ablation_a2
EMB = dict(zip(pd.read_parquet(f'{P}/{POOL}_meta.parquet').prompt, np.load(f'{P}/{POOL}_emb_{TAG}.npy')))
num = lambda v: float(v) if isinstance(v, (int, float)) and v >= 0 else 0.0
CTX = dict(seed=RS, device='cuda' if torch.cuda.is_available() else 'cpu', n_threads=int(os.environ.get('AR_THREADS', '8')))


def load(seed):
    d = f'{out}/data/{POOL}/seed{seed}_split0.7'; tr, te = ([json.loads(l) for l in open(f'{d}/{f}.jsonl')] for f in ('train', 'test'))
    return tr, te, sorted({m for it in tr for m in it['records']})


def data(items, M):
    q = [it['query'] for it in items]; E = np.stack([EMB[x] for x in q]).astype(np.float32)
    Y = np.array([[num(it['records'].get(m)) for m in M] for it in items], np.float32)
    C = np.array([[((it.get('usages') or {}).get(m) or {}).get('completion_tokens') or 0 for m in M] for it in items], np.float32)
    return RouteData(M, E, q, q, [it['dataset'] for it in items], Y, C)


def fit(variant, tr):
    os.environ['A2_VARIANT'] = variant; r = ablation_a2.Router(); r.fit(tr, CTX); return r


def parts(r, Q):
    """The estimates that the router averages, one by one, and the neighbour lists behind them (same arithmetic as Router.score)."""
    k = min(r.k, len(r.E)); nn_raw = np.argpartition(-(Q @ r.E.T), k - 1, axis=1)[:, :k]; o = dict(knn=r.Y[nn_raw].mean(1)); nns = []
    with torch.no_grad():
        Xq = torch.tensor(Q, device=r.dev)
        if r.nets: o['mlp'] = np.mean([torch.sigmoid(net(Xq)).cpu().numpy() for net in r.nets], 0)
        for Wd, Z, z2 in r.Ws:
            zq = Xq @ Wd; D2 = zq.pow(2).sum(1, keepdim=True) + z2[None] - 2 * zq @ Z.T; nns.append(torch.topk(-D2, k, 1).indices.cpu().numpy())
    if nns: o['nca'] = np.mean([r.Y[n].mean(1) for n in nns], 0)
    return o, nn_raw, nns


def estimates(tr, te, bce=False):
    """{name: ([n, M] estimate in [0, 1], [n] routed model)}, neighbour lists {name: [lists]}"""
    Q = np.ascontiguousarray(te.emb, np.float32)
    if SET == 'logreg':
        import logreg; r = logreg.Router(); r.fit(tr, CTX); p = np.asarray(r.score(te), np.float64)
        return {'logreg': (p, rank_from_scores(p)[:, 0])}, {}
    r = fit('full', tr); o, nn_raw, nns = parts(r, Q); prior = r.prior; nb = dict(knn=[nn_raw], nca=nns)
    est = {n: (p, rank_from_scores(np.asarray(p + 1e-4 * prior, np.float64))[:, 0]) for n, p in o.items()}
    S = np.asarray(r.score(te), np.float64); est['full'] = ((o['knn'] + o['mlp'] + o['nca']) / 3, rank_from_scores(S)[:, 0])
    if bce:
        r2 = fit('ncabce', tr); o2, _, nns2 = parts(r2, Q); nb['ncabce'] = nns2
        est['ncabce'] = (o2['nca'], rank_from_scores(np.asarray(r2.score(te), np.float64))[:, 0])
    return est, nb


def auc(p, y):
    pos = y > 0.5; n1 = int(pos.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return float((rankdata(p)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_ds(v, ds, names): return {d: float(np.nanmean(v[ds == d])) for d in names}


def stats(p, pick, Y, ds, names):
    n, M = Y.shape; got = Y[np.arange(n), pick]; nc = (Y > 0.5).sum(1); yb = (Y > 0.5).astype(np.float32)
    o = dict(acc=per_ds(got, ds, names), brier=per_ds(((p - yb) ** 2).mean(1), ds, names),
             auc_pooled=float(np.nanmean([auc(p[:, j], yb[:, j]) for j in range(M)])),
             auc_within={d: float(np.nanmean([auc(p[ds == d, j], yb[ds == d, j]) for j in range(M)])) for d in names},
             nonmodal={d: float(1 - np.bincount(pick[ds == d], minlength=M).max() / (ds == d).sum()) for d in names},
             n_by_nc=[int((nc == c).sum()) for c in range(M + 1)], hit_by_nc=[float(got[nc == c].sum()) for c in range(M + 1)],
             n_by_nc_ds={d: [int(((nc == c) & (ds == d)).sum()) for c in range(M + 1)] for d in names},
             hit_by_nc_ds={d: [float(got[(nc == c) & (ds == d)].sum()) for c in range(M + 1)] for d in names})
    return o


def neigh(nns, nn_raw, Ytr, dtr, Y, ds, names):
    n = len(Y); yq = (Y > 0.5).astype(np.float32); yt = (Ytr > 0.5).astype(np.float32); A = np.zeros((n, len(Ytr)), bool)
    np.put_along_axis(A, nn_raw, True, 1); r = []
    for nn in nns:
        inter = np.einsum('qm,qkm->qk', yq, yt[nn]); nk = yt[nn].sum(2); nq = yq.sum(1, keepdims=True); un = nq + nk - inter
        with np.errstate(invalid='ignore', divide='ignore'):
            jac = np.where(un > 0, inter / un, np.nan); tp = np.where(nk > 0, inter / nk, np.nan)
        r.append(dict(purity=per_ds((dtr[nn] == ds[:, None]).mean(1), ds, names), overlap=per_ds(np.take_along_axis(A, nn, 1).mean(1), ds, names),
                      jaccard=per_ds(np.nanmean(jac, 1), ds, names), transfer=per_ds(np.nanmean(tp, 1), ds, names)))
    return {k: {d: float(np.mean([x[k][d] for x in r])) for d in names} for k in r[0]}


def sub(items, idx): return [items[i] for i in idx]


for seed in seeds:
    res = f'{out}/analysis/{mode}.{POOL}.{seed}' + (f'@{RS}' if RS else '') + ('' if SET == 'a2' else f'.{SET}') + '.json'
    if os.path.exists(res): continue
    tr, te, M = load(seed); R = dict(pool=POOL, seed=seed, rs=RS, mode=mode, models=M)
    if mode == 'nn':
        dtr, dte = data(tr, M), data(te, M); ds = np.array(dte.dataset); names = sorted(set(ds)); est, nb = estimates(dtr, dte, bce=True)
        R['est'] = {n: stats(p, pick, dte.Y, ds, names) for n, (p, pick) in est.items()}
        R['neigh'] = {n: neigh(l, nb['knn'][0], dtr.Y, np.array(dtr.dataset), dte.Y, ds, names) for n, l in nb.items()}
        R['base_rate'] = per_ds((dte.Y > 0.5).mean(1), ds, names)
    elif mode == 'frac':
        dte = data(te, M); ds = np.array(dte.dataset); names = sorted(set(ds)); dtr_all = np.array([it['dataset'] for it in tr]); R['frac'] = {}
        perm = np.random.RandomState(1000 * int(seed)).permutation(len(tr))
        for f in [float(x) for x in os.environ.get('A2_FRACS', '0.125,0.25,0.5,1').split(',')]:
            idx = np.sort(np.concatenate([perm[dtr_all[perm] == d][:max(2, int(round(f * (dtr_all == d).sum())))] for d in names]))
            est, _ = estimates(data(sub(tr, idx), M), dte)
            R['frac'][str(f)] = dict(n=len(idx), acc={n: per_ds(dte.Y[np.arange(len(ds)), pick], ds, names) for n, (p, pick) in est.items()})
            print(seed, f, len(idx), {n: round(100 * float(np.mean(list(v.values()))), 2) for n, v in R['frac'][str(f)]['acc'].items()}, flush=True)
    elif mode == 'lobo':
        items = tr + te; dall = np.array([it['dataset'] for it in items]); names = sorted(set(dall)); R['lobo'] = {}
        for d in names:
            dtr, dte = data(sub(items, np.where(dall != d)[0]), M), data(sub(items, np.where(dall == d)[0]), M)
            est, _ = estimates(dtr, dte); n = len(dte.Y); dt = np.array(dtr.dataset)
            bs = int(np.argmax(np.mean([dtr.Y[dt == x].mean(0) for x in sorted(set(dt))], 0)))       # best single model on the training benchmarks
            R['lobo'][d] = dict(n=n, acc={k: float(dte.Y[np.arange(n), pick].mean()) for k, (p, pick) in est.items()},
                                best_single=float(dte.Y[:, bs].mean()), best_here=float(dte.Y.mean(0).max()), random=float(dte.Y.mean()),
                                oracle=float(dte.Y.max(1).mean()))
            print(d, n, {k: round(100 * v, 2) for k, v in R['lobo'][d]['acc'].items()}, round(100 * R['lobo'][d]['best_single'], 2), flush=True)
    json.dump(R, open(res + '.tmp', 'w')); os.replace(res + '.tmp', res); print('done', mode, POOL, seed, RS, flush=True)
    if mode == 'lobo': break
