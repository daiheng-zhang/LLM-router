"""Evaluate a router with the LLMRouterBench paper protocol on the visible data.

  python evaluate.py [--router router.py] [--splits 5] [--seeds 1] [--confirm] [--ref cluster32,knn160,logreg0.3]
                     [--jobs 4] [--tag note] [--per-dataset]

Protocol: random 70/30 splits per benchmark with fixed seeds (splits 0-4 are the same for any --splits <= 10); fit on
the 70%, route the 30%. Every (split, seed) run is a fresh Router() that gets ctx['seed'] = seed and the training rows
in a different random order, so --seeds R averages out initialisation luck (k-means and the like).
--confirm = 10 further splits that development calls never touch, x 3 seeds (overrides --splits / --seeds).
acc_d = top-1 accuracy on benchmark d, averaged over splits and seeds. All in percent:
  AvgAcc = mean_d acc_d                                    <- the objective (the paper's headline metric)
  Gain@B = mean_d (acc_d / acc_d[best single model] - 1)   best single = model with the highest AvgAcc, in hindsight
  Gain@R = mean_d (acc_d / acc_d[random routing] - 1)
  Gap@O  = mean_d (1 - acc_d / acc_d[oracle])              oracle = correct whenever any model is correct
  hard@k = on queries that only 1-3 models answer correctly: share with a correct model in your top k
"vs" = paired difference to reference routers on the same splits, as [point, 2.5%, 97.5%]: bootstrap over queries
(resampled within benchmark) and over the seeds of both routers. With --seeds 1 the interval cannot see your router's
own seed noise. --ref: names in refs/, or paths to picks that earlier calls saved in history/*.npz; 'none' to skip.
The (split, seed) runs are spread over --jobs worker processes (one GPU each, AR_THREADS CPU threads each).
Every call is logged to eval_log.jsonl; the router file and its picks are copied to history/.
"""
import argparse, importlib.util, json, os, sys, time, hashlib, shutil, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arlib import load_split, concat, run_router, rank_from_scores, CORRECT

FIT_LIMIT_S = 180      # hard limit per fit() call
SCORE_LIMIT_MS = 20    # hard limit per routed query (score() time / n)
RATIO = 0.7; DEV_SPLITS = 10; CONFIRM = (10, 3); TOPK = 5      # confirm: 10 splits (ids 10-19) x 3 seeds


def load_router(path):
    d = os.path.dirname(os.path.abspath(path))
    if d not in sys.path: sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location('router_mod', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Router


def make_splits(dataset, ids):
    """[len(ids), N] bool, True = test part. Per benchmark: shuffle, first int(0.7 n) train (as in the paper)."""
    ds = np.array(dataset); out = np.zeros((len(ids), len(ds)), bool)
    for i, s in enumerate(ids):
        rng = np.random.RandomState(7000 + s)
        for d in sorted(set(ds)):
            idx = np.where(ds == d)[0]; rng.shuffle(idx); out[i, idx[int(len(idx) * RATIO):]] = True
    return out


def paper_metrics(top, masks, Y, ds):
    """top [R, S, N, k] ranked picks per seed and split (-1 outside the test part). Metrics in percent, seeds averaged."""
    names = sorted(set(ds)); C = Y > CORRECT; nc = C.sum(1); hard = (nc >= 1) & (nc <= 3); R, S = top.shape[:2]
    acc = np.zeros((R, S, len(names))); single = np.zeros((S, len(names), Y.shape[1])); orc = np.zeros((S, len(names)))
    hk = np.zeros((R, S, 3)); nh = []
    for s in range(S):
        te = np.where(masks[s])[0]; d = ds[te]; h = hard[te]; nh.append(int(h.sum()))
        for j, n in enumerate(names):
            k = d == n; single[s, j] = Y[te][k].mean(0); orc[s, j] = Y[te][k].max(1).mean()
        for r in range(R):
            t = top[r, s, te].astype(int); got = Y[te, t[:, 0]]
            for j, n in enumerate(names): acc[r, s, j] = got[d == n].mean()
            for i, kk in enumerate((1, 3, 5)): hk[r, s, i] = C[te[:, None], t[:, :kk]].any(1)[h].mean()
    a = acc.mean((0, 1)); sg = single.mean(0); b = sg[:, sg.mean(0).argmax()]; r_ = sg.mean(1); o = orc.mean(0)
    out = {'AvgAcc': 100 * a.mean(), 'Gain@B': 100 * (a / b - 1).mean(), 'Gain@R': 100 * (a / r_ - 1).mean(),
           'Gap@O': 100 * (1 - a / o).mean(), 'hard@1': 100 * hk[..., 0].mean(), 'hard@3': 100 * hk[..., 1].mean(),
           'hard@5': 100 * hk[..., 2].mean(), 'sd_over_splits': 100 * acc.mean((0, 2)).std(ddof=1) if S > 1 else 0.0,
           'sd_over_seeds': 100 * acc.mean((1, 2)).std(ddof=1) if R > 1 else 0.0,
           'best_single_AvgAcc': 100 * b.mean(), 'dataset_oracle_AvgAcc': 100 * sg.max(1).mean(),
           'oracle_AvgAcc': 100 * o.mean(), 'n_test_per_split': int(masks[0].sum()), 'n_hard_per_split': float(np.mean(nh))}
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}, {n: round(100 * a[j], 2) for j, n in enumerate(names)}


def paired(top, ref, masks, Y, ds, reps=500):
    """Paired difference (ours - ref) in AvgAcc and hard@1, percent points, with a 95% bootstrap interval.
    top [R, S, N, k], ref [R', S, N, k]. Each draw resamples the queries within benchmark (one draw reused in every
    split a query is tested in) and the seeds of each router."""
    S = len(masks); names, grp = np.unique(ds, return_inverse=True); N = len(ds); C = (Y > CORRECT).astype(np.float32)
    nc = C.sum(1); H = ((nc >= 1) & (nc <= 3)).astype(np.float32); M = masks.astype(np.float32)

    def gain(t):   # [R, S, N] score of the top-1 pick, and its correctness on the hard queries; 0 outside the test part
        G = np.zeros((len(t), S, N), np.float32); Gh = np.zeros((len(t), S, N), np.float32)
        for r in range(len(t)):
            for s in range(S):
                te = np.where(masks[s])[0]; p = t[r, s, te, 0].astype(int); G[r, s, te] = Y[te, p]; Gh[r, s, te] = C[te, p] * H[te]
        return G, Gh
    Ga, Gha = gain(top); Gb, Ghb = gain(ref)
    rng = np.random.RandomState(0); W = np.ones((reps + 1, N), np.float32)
    for g in range(len(names)):
        idx = np.where(grp == g)[0]; W[1:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=reps)

    def seed_w(R):
        w = np.full((reps + 1, R), 1.0 / R, np.float32)
        if R > 1: w[1:] = rng.multinomial(R, np.ones(R) / R, size=reps) / R
        return w
    wa, wb = seed_w(len(Ga)), seed_w(len(Gb)); Gm = np.eye(len(names), dtype=np.float32)[grp]
    acc = np.zeros(reps + 1); hd = np.zeros(reps + 1)
    for s in range(S):
        D = wa @ Ga[:, s] - wb @ Gb[:, s]; Dh = wa @ Gha[:, s] - wb @ Ghb[:, s]
        acc += (((W * D) @ Gm) / ((W * M[s]) @ Gm)).mean(1) / S; hd += (W * Dh).sum(1) / (W * M[s] * H).sum(1) / S
    f = lambda v: [round(100 * float(v[0]), 2), round(100 * float(np.percentile(v[1:], 2.5)), 2), round(100 * float(np.percentile(v[1:], 97.5)), 2)]
    return {'dAvgAcc': f(acc), 'dHard@1': f(hd)}


_DATA = None
def load_data():
    global _DATA
    if _DATA is None:
        d = os.path.join(HERE, 'data'); _DATA = concat(load_split(d, 'fit'), load_split(d, 'val'))
    return _DATA


def _init(counter, gpus):
    """Worker start: pin this worker to one of the visible GPUs (before torch is imported)."""
    with counter.get_lock():
        i = counter.value; counter.value += 1
    if gpus: os.environ['CUDA_VISIBLE_DEVICES'] = gpus[i % len(gpus)]


def run_one(job):
    """One (split, seed) run in a fresh Router(). Returns the ranked picks of the test part and the timings."""
    path, split_id, seed = job; data = load_data(); mask = make_splits(data.dataset, [split_id])[0]
    te = np.where(mask)[0]; tr = np.where(~mask)[0]
    tr = tr[np.random.RandomState(9000 + 100 * split_id + seed).permutation(len(tr))]     # row order is part of the seed
    try:
        import torch; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        dev = 'cpu'
    ctx = dict(seed=seed, device=dev, n_threads=int(os.environ.get('AR_THREADS', '16')))
    Sk, tf, ts = run_router(load_router(path), data.subset(tr), data.subset(te), ctx)
    return split_id, seed, te, rank_from_scores(Sk)[:, :TOPK].astype(np.int8), tf, ts


def evaluate(router, split_ids, seeds, jobs):
    """-> top [R, S, N, TOPK] (int8, -1 outside the test part), timings [(fit_s, score_s, n_test)]"""
    N = len(load_data()); top = np.full((seeds, len(split_ids), N, TOPK), -1, np.int8); timing = []
    todo = [(os.path.abspath(router), s, r) for r in range(seeds) for s in split_ids]; jobs = max(1, min(jobs, len(todo)))
    if jobs == 1:
        results = map(run_one, todo)
    else:
        gpus = [g for g in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if g]
        c = mp.get_context('spawn'); pool = c.Pool(jobs, initializer=_init, initargs=(c.Value('i', 0), gpus)); results = pool.imap_unordered(run_one, todo)
    for s, r, te, t, tf, ts in results:
        top[r, split_ids.index(s), te] = t; timing.append((tf, ts, len(te)))
    if jobs > 1: pool.close(); pool.join()
    return top, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--router', default=os.path.join(HERE, 'router.py'))
    ap.add_argument('--splits', type=int, default=5)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--confirm', action='store_true')
    ap.add_argument('--ref', default='cluster32,knn160,logreg0.3')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--tag', default='')
    ap.add_argument('--per-dataset', action='store_true')
    ap.add_argument('--save-picks', default='')
    a = ap.parse_args()
    if a.confirm: ids = list(range(DEV_SPLITS, DEV_SPLITS + CONFIRM[0])); R = CONFIRM[1]; key = 'top_confirm'
    else: ids = list(range(max(1, min(a.splits, DEV_SPLITS)))); R = max(1, min(a.seeds, 5)); key = 'top'
    data = load_data(); Y = data.Y; ds = np.array(data.dataset); masks = make_splits(data.dataset, ids); S = len(ids)
    top, timing = evaluate(a.router, ids, R, min(a.jobs, 8))
    m, per = paper_metrics(top, masks, Y, ds)
    vs = {}
    for r in [x for x in a.ref.split(',') if x and x != 'none']:
        p = r if r.endswith('.npz') else os.path.join(HERE, 'refs', r + '.npz')
        z = np.load(p) if os.path.exists(p) else {}
        if key not in z: vs[r] = f'no {key} picks in {p}' if os.path.exists(p) else 'not found'; continue
        rt = z[key]; n = min(S, rt.shape[1])
        vs[os.path.basename(r).replace('.npz', '')] = dict(paired(top[:, :n], rt[:, :n], masks[:n], Y, ds), splits=n, ref_seeds=len(rt))
    fit_max = max(t[0] for t in timing); ms = max(1000 * t[1] / t[2] for t in timing)
    ok = fit_max <= FIT_LIMIT_S and ms <= SCORE_LIMIT_MS
    src = open(a.router).read(); h = hashlib.sha1(src.encode()).hexdigest()[:10]
    os.makedirs(os.path.join(HERE, 'history'), exist_ok=True); stamp = f'{time.strftime("%H%M%S")}_{h}'
    shutil.copy(a.router, os.path.join(HERE, 'history', stamp + '.py'))
    np.savez_compressed(os.path.join(HERE, 'history', stamp + '.npz'), **{key: top})
    if a.save_picks:
        os.makedirs(os.path.dirname(os.path.abspath(a.save_picks)), exist_ok=True)
        old = dict(np.load(a.save_picks)) if os.path.exists(a.save_picks) else {}
        np.savez_compressed(a.save_picks, **{**old, key: top})
    log = os.path.join(HERE, 'eval_log.jsonl')
    n_conf = sum(1 for l in open(log) if '"mode": "confirm"' in l) if os.path.exists(log) else 0
    rec = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), router=os.path.relpath(a.router, HERE), sha=h, tag=a.tag,
               mode='confirm' if a.confirm else 'dev', splits=S, seeds=R, picks=f'history/{stamp}.npz',
               fit_s_max=round(fit_max, 2), score_ms_per_query_max=round(ms, 3), within_limits=ok, paper=m, vs=vs)
    if a.confirm: rec['confirm_call'] = n_conf + 1
    with open(log, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    print(json.dumps(rec, indent=1))
    if a.per_dataset:
        print('per-benchmark acc', json.dumps(per))
    if a.confirm:
        print(f'confirm call #{n_conf + 1}: these splits are your only unbiased check; every look at them spends some of that.')
    if not ok:
        print(f'WARNING: over the limits (fit <= {FIT_LIMIT_S}s, score <= {SCORE_LIMIT_MS} ms/query); '
              'such a router is disqualified in the final scoring.')


if __name__ == '__main__':
    main()
