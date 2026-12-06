"""Hidden scoring of a router: ID test30, leave-one-dataset-out on test30, unseen flagship pool.
usage: python hidden_eval.py ROUTER_PY OUT_PREFIX [--skip-lodo]"""
import os, sys, json, time, importlib.util, numpy as np, pandas as pd
AR = (os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); P = f'{AR}/hidden/pools'
sys.path.insert(0, f'{AR}/agent_base')     # official copy of arlib
from arlib import RouteData, metrics, best_single, run_router, CORRECT


def pool(name):
    meta = pd.read_parquet(f'{P}/{name}_meta.parquet'); m = np.load(f'{P}/{name}_mats.npz')
    emb = np.load(f'{P}/{name}_emb.npy').astype(np.float32)
    Y = np.nan_to_num(m['Y'], nan=0.0).astype(np.float32)
    ct = m['ct'].copy(); med = np.nanmedian(ct, 0); ct = np.where(np.isnan(ct), med[None, :], ct).astype(np.float32)
    usd = m['cost'].copy(); usd = np.where(np.isnan(usd), np.nanmedian(usd, 0)[None, :], usd)
    d = RouteData([str(x) for x in m['models']], emb, meta.origin_query.tolist(), meta.prompt.tolist(),
                  meta.dataset.tolist(), Y, ct, meta.qid.tolist())
    tr = np.where(meta.part.values == 'train70')[0]; te = np.where(meta.part.values == 'test30')[0]
    return d, tr, te, usd


def load_router(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location('router_mod', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Router


def main():
    path, out = sys.argv[1], sys.argv[2]; skip_lodo = '--skip-lodo' in sys.argv
    R = load_router(path)
    ctx = dict(seed=0, device='cuda', n_threads=int(os.environ.get('AR_THREADS', '16')))
    res = {}; dump = {}
    d, tr, te, _ = pool('small')
    trd, ted = d.subset(tr), d.subset(te)
    S, tf, ts = run_router(R, trd, ted, ctx)
    res['id'] = metrics(S, ted, best_single(trd)); res['id']['fit_s'] = tf; res['id']['score_ms'] = 1000 * ts / len(te)
    dump['id_S'] = S
    if not skip_lodo:
        ds = np.array(d.dataset); Sl = np.zeros_like(S); tds = ds[te]
        for name in sorted(set(ds)):
            trk = tr[ds[tr] != name]; tek = te[ds[te] == name]
            Sk, _, _ = run_router(R, d.subset(trk), d.subset(tek), ctx)
            Sl[tds == name] = Sk
        res['lodo'] = metrics(Sl, ted, best_single(trd)); dump['lodo_S'] = Sl
    f, ftr, fte, usd = pool('flagship')
    ftrd, fted = f.subset(ftr), f.subset(fte)
    Sf, tf2, ts2 = run_router(R, ftrd, fted, ctx)
    res['flagship'] = metrics(Sf, fted, best_single(ftrd)); res['flagship']['fit_s'] = tf2
    top1 = np.argsort(-Sf, 1, kind='stable')[:, 0]
    res['flagship']['mean_usd'] = float(usd[fte][np.arange(len(fte)), top1].mean())
    res['flagship']['best_single_usd'] = float(usd[fte][:, best_single(ftrd)].mean())
    dump['flag_S'] = Sf
    json.dump(res, open(out + '.json', 'w'), indent=1)
    np.savez_compressed(out + '_scores.npz', **dump)
    for k, v in res.items():
        print(k, {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)})


if __name__ == '__main__':
    main()
