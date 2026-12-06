"""Evaluate a router on the agent-visible data.

  python evaluate.py [--router path/to/router.py] [--mode cv|val|lodo|all] [--tag note]

  cv   (default) 5-fold CV over fit+val (stratified by dataset, fixed folds) -- main search signal
  val  fit on data/fit, score data/val
  lodo leave-one-dataset-out over fit+val: fit without benchmark D, score D (generalisation to unseen tasks)

Every call is logged (metrics + a copy of the router file) to eval_log.jsonl and history/.
Objective J = avg_acc + 0.5 * rare_recall@1   (avg_acc = mean over benchmarks of top-1 accuracy;
rare = queries that only 1-3 of the models answer correctly).
"""
import argparse, importlib.util, json, os, sys, time, hashlib, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arlib import load_split, concat, metrics, best_single, folds_by_dataset, run_router

FIT_LIMIT_S = 180      # hard limit per fit() call on ~6.4k queries
SCORE_LIMIT_MS = 20    # hard limit per routed query (score() time / n)


def load_router(path):
    d = os.path.dirname(os.path.abspath(path))
    if d not in sys.path: sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location('router_mod', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Router


def ctx():
    try:
        import torch; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        dev = 'cpu'
    return dict(seed=0, device=dev, n_threads=int(os.environ.get('AR_THREADS', '16')))


def summarize(m):
    keys = ['J', 'avg_acc', 'rare_recall@1', 'rare_recall@3', 'rare_recall@5', 'rare1_recall@1', 'rare2_recall@1',
            'rare3_recall@1', 'micro_acc', 'best_single_avg_acc', 'oracle_avg_acc', 'gap_closed', 'mean_cost', 'n', 'n_rare']
    return {k: (round(m[k], 4) if isinstance(m.get(k), float) else m.get(k)) for k in keys if k in m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--router', default=os.path.join(HERE, 'router.py'))
    ap.add_argument('--mode', default='cv', choices=['cv', 'val', 'lodo', 'all'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--per-dataset', action='store_true')
    a = ap.parse_args()
    R = load_router(a.router)
    fit = load_split(os.path.join(HERE, 'data'), 'fit'); val = load_split(os.path.join(HERE, 'data'), 'val')
    allv = concat(fit, val)
    res = {}; timing = []
    modes = ['cv', 'val', 'lodo'] if a.mode == 'all' else [a.mode]
    for mode in modes:
        if mode == 'val':
            S, tf, ts = run_router(R, fit, val, ctx()); timing.append((tf, ts, len(val)))
            res['val'] = metrics(S, val, best_single(fit))
        elif mode == 'cv':
            f = folds_by_dataset(allv); S = np.zeros(allv.Y.shape); bs = []
            for k in range(5):
                tr = allv.subset(np.where(f != k)[0]); te = allv.subset(np.where(f == k)[0])
                Sk, tf, ts = run_router(R, tr, te, ctx()); timing.append((tf, ts, len(te)))
                S[f == k] = Sk
            res['cv'] = metrics(S, allv, best_single(allv))
        elif mode == 'lodo':
            ds = np.array(allv.dataset); per = {}; Ss = np.zeros(allv.Y.shape)
            for d in sorted(set(ds)):
                tr = allv.subset(np.where(ds != d)[0]); te = allv.subset(np.where(ds == d)[0])
                Sk, tf, ts = run_router(R, tr, te, ctx()); timing.append((tf, ts, len(te)))
                Ss[ds == d] = Sk
            res['lodo'] = metrics(Ss, allv, best_single(allv))
    fit_max = max(t[0] for t in timing); ms = max(1000 * t[1] / t[2] for t in timing)
    ok = fit_max <= FIT_LIMIT_S and ms <= SCORE_LIMIT_MS
    src = open(a.router).read(); h = hashlib.sha1(src.encode()).hexdigest()[:10]
    os.makedirs(os.path.join(HERE, 'history'), exist_ok=True)
    shutil.copy(a.router, os.path.join(HERE, 'history', f'{time.strftime("%H%M%S")}_{h}.py'))
    rec = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), router=os.path.relpath(a.router, HERE), sha=h, tag=a.tag,
               fit_s_max=round(fit_max, 2), score_ms_per_query_max=round(ms, 3), within_limits=ok,
               **{m: summarize(v) for m, v in res.items()})
    with open(os.path.join(HERE, 'eval_log.jsonl'), 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    print(json.dumps(rec, indent=1))
    if a.per_dataset:
        for m, v in res.items():
            print(m, json.dumps({k: round(x, 4) for k, x in v['per_dataset'].items()}))
            print(m, 'top1 share', json.dumps(v['top1_model_share']))
    if not ok:
        print(f'WARNING: over the limits (fit <= {FIT_LIMIT_S}s, score <= {SCORE_LIMIT_MS} ms/query); '
              'such a router is disqualified in the final scoring.')


if __name__ == '__main__':
    main()
