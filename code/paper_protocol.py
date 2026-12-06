"""Score a router under the LLMRouterBench paper protocol: 70/30 splits with seeds 42/999/2024/2025/3407
(masks from paper_splits.py), router refit on each split, both pools.
usage: python paper_protocol.py ROUTER_PY OUT_PREFIX
Writes <out>.json (per pool x seed: per-dataset accuracy, hard-subset recall@k, cost) and <out>_top5.npz."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_eval import pool, load_router, P
from arlib import run_router, metrics, best_single, rank_from_scores


def main():
    path, out = sys.argv[1], sys.argv[2]
    R = load_router(path)
    try:
        import torch; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        dev = 'cpu'
    ctx = dict(seed=0, device=dev, n_threads=int(os.environ.get('AR_THREADS', '16')))
    res = {'device': dev}; dump = {}
    for name in os.environ.get('PP_POOLS', 'small,flagship').split(','):
        d, _, _, usd = pool(name); sp = np.load(f'{P}/{name}_paper_splits.npz'); res[name] = {}
        for seed, mask in zip(sp['seeds'], sp['test']):
            tr = np.where(~mask)[0]; te = np.where(mask)[0]
            trd, ted = d.subset(tr), d.subset(te)
            S, tf, ts = run_router(R, trd, ted, ctx)
            m = metrics(S, ted, best_single(trd)); top5 = rank_from_scores(S)[:, :5]
            m.update(fit_s=tf, score_ms=1000 * ts / len(te), mean_usd=float(usd[te][np.arange(len(te)), top5[:, 0]].mean()))
            res[name][str(int(seed))] = m; dump[f'{name}_{int(seed)}'] = top5.astype(np.int16)
            print(name, int(seed), {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}, flush=True)
            json.dump(res, open(out + '.json', 'w'), indent=1)
    np.savez_compressed(out + '_top5.npz', **dump)


if __name__ == '__main__':
    main()
