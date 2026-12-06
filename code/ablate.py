"""Run one job of an ablation job file (ablate_jobs.py) on the hidden pools.
usage: python ablate.py JOBS_JSON NAME OUT_DIR
job = {router: path under AR, kw: Router kwargs, env: {VAR: value}, seed: ctx seed, splits: 'paper'|'fresh',
       train_frac: share of each benchmark's training part that is kept,
       lodo: true = leave one benchmark out on the first split (fit on the other benchmarks' training part, route its test part);
             'all' = same without a split (fit on all queries of the other benchmarks, route all of its queries),
       models: {seed: s} = random half of the model pool (picks are saved as indices into the full pool)}
Writes OUT_DIR/NAME.json (AvgAcc, timing) and NAME_top5.npz (keys <pool>_<seed>, <pool>_lodo or <pool>_lodoall; rows = test rows in order)."""
import os, sys, json, dataclasses, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_eval import pool, load_router, P, AR
from arlib import run_router, rank_from_scores


def acc(top1, d, te):
    ds = np.array(d.dataset)[te]; got = d.Y[te, top1]
    return float(np.mean([got[ds == n].mean() for n in sorted(set(ds))]))


def main():
    jobs = json.load(open(sys.argv[1])); name = sys.argv[2]; out = f'{sys.argv[3]}/{name}'; j = jobs[name]
    os.environ.update({k: str(v) for k, v in j.get('env', {}).items()})
    R0 = load_router(f"{AR}/{j['router']}"); kw = j.get('kw', {}); R = (lambda: R0(**kw)) if kw else R0
    try:
        import torch; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        dev = 'cpu'
    ctx = dict(seed=int(j.get('seed', 0)), device=dev, n_threads=int(os.environ.get('AR_THREADS', '16')))
    frac = float(j.get('train_frac', 1.0)); res = {'job': j, 'device': dev}; dump = {}
    for pname in j.get('pools', 'small,flagship').split(','):
        d, _, _, _ = pool(pname); cols = np.arange(len(d.model_names))
        if j.get('models'):
            cols = np.sort(np.random.RandomState(int(j['models']['seed'])).choice(len(cols), len(cols) // 2, replace=False))
            d = dataclasses.replace(d, model_names=[d.model_names[c] for c in cols], Y=d.Y[:, cols], cost=d.cost[:, cols])
        sp = np.load(f"{P}/{pname}_{j.get('splits', 'paper')}_splits.npz"); ds = np.array(d.dataset)
        res[pname] = {}
        for seed, mask in zip(sp['seeds'], sp['test']):
            tr = np.where(~mask)[0]; te = np.where(mask)[0]
            if j.get('lodo') == 'all': tr = te = np.arange(len(ds))
            if frac < 1:      # same subsample for every router: per benchmark, a fixed random share of the training part
                rng = np.random.RandomState(1000 + int(seed))
                tr = np.sort(np.concatenate([rng.permutation(tr[ds[tr] == n])[:max(2, int(round(frac * (ds[tr] == n).sum())))]
                                             for n in sorted(set(ds))]))
            if j.get('lodo'):   # route each benchmark with a router that never saw it
                top5 = np.zeros((len(te), 5), np.int16); tf = ts = 0.0
                for n in sorted(set(ds)):
                    k = ds[te] == n; S, a, b = run_router(R, d.subset(tr[ds[tr] != n]), d.subset(te[k]), ctx)
                    top5[k] = rank_from_scores(S)[:, :5]; tf = max(tf, a); ts += b
                key = 'lodoall' if j['lodo'] == 'all' else 'lodo'
            else:
                S, tf, ts = run_router(R, d.subset(tr), d.subset(te), ctx); top5 = rank_from_scores(S)[:, :5]; key = str(int(seed))
            res[pname][key] = dict(avg_acc=acc(top5[:, 0], d, te), n_train=int(len(tr)), fit_s=tf, score_ms=1000 * ts / len(te))
            dump[f'{pname}_{key}'] = cols[top5].astype(np.int16)
            print(pname, key, round(100 * res[pname][key]['avg_acc'], 2), f'fit {tf:.1f}s', flush=True)
            json.dump(res, open(out + '.json', 'w'), indent=1)
            if j.get('lodo'): break
    np.savez_compressed(out + '_top5.npz', **dump)


if __name__ == '__main__':
    main()
