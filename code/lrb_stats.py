"""Reading the result files of an LLM-router checkout (LRB_AR in the environment, else sys.argv[1]) and the paired
bootstrap; used by make_tables.py in the paper repository and by code/extra_compare.py in LLM-router, which hold the
same file. A Pool holds the 15 test splits of one model pool; Pool.G(run) loads the picks of a run scored under the
pool's embedding tag. AvgAcc is LLMRouterBench's own number (mean over benchmarks of top-1 accuracy). Paired
differences: 1000 bootstrap draws over queries (within benchmark, one draw reused in every split a query is tested in)
and over the router seeds of both routers."""
import os, sys, json, glob, hashlib, re, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); AR = os.path.abspath(os.environ.get('LRB_AR') or sys.argv[1])
EVS = [f'{AR}/hidden/evals/lrb', f'{AR}/hidden/evals/lrb_abl', f'{AR}/hidden/evals/lrb_gen']; TAG = 'gte_prompt'
SEEDS = [42, 999, 2024, 2025, 3407] + list(range(1, 11)); REPS = 1000
VIEWS = {'seed42': slice(0, 1), 'paper5': slice(0, 5), 'fresh10': slice(5, 15), 'all15': slice(0, 15)}
num = lambda v: float(v) if isinstance(v, (int, float)) and v >= 0 else 0.0
NUM = {}                                                     # everything the text quotes, dumped to numbers.json


def find(pool, sd, nm, tag=TAG):
    for ev in EVS:
        f = f'{ev}/{tag}/{pool}.{sd}.{nm}.json'
        if os.path.exists(f): return f
    return None


class Pool:
    def __init__(s, name, tag=TAG):
        s.name = name; s.tag = tag; s.cache = {}; row = {}; ds = []; s.rows = []; s.Yte = []; s.dte = []
        for sd in SEEDS:      # query identity = hash of the query text in their test file; their evaluation keeps that file's order
            r = []; it = [json.loads(l) for l in open(f'{EVS[0]}/data/{name}/seed{sd}_split0.7/test.jsonl')]
            if not s.rows: s.models = sorted(it[0]['records'])
            for x in it:
                k = hashlib.md5(x['query'].encode()).hexdigest()
                if k not in row: row[k] = len(ds); ds.append(x['dataset'])
                r.append(row[k])
            s.rows.append(np.array(r)); s.Yte.append(np.array([[num(x['records'].get(m)) for m in s.models] for x in it], np.float32))
            s.dte.append(np.array([x['dataset'] for x in it]))
        N = len(ds); s.ds = np.array(ds); s.grp, s.dnames = pd.factorize(s.ds, sort=True); s.dnames = list(s.dnames); s.M = np.zeros((len(SEEDS), N), np.float32)
        for i, r in enumerate(s.rows): s.M[i, r] = 1
        rng = np.random.RandomState(0); s.W = np.ones((REPS + 1, N), np.float32)
        for g in range(len(s.dnames)):
            idx = np.where(s.grp == g)[0]; s.W[1:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=REPS)
        s.Gm = np.eye(len(s.dnames), dtype=np.float32)[s.grp]
        per = lambda v, d: np.array([v[d == n].mean(0) for n in s.dnames])                   # [D] or [D, M]
        s.single = np.stack([per(Y, d) for Y, d in zip(s.Yte, s.dte)]); s.orc = np.stack([per(Y.max(1), d) for Y, d in zip(s.Yte, s.dte)])

    def G(s, router):
        """([R, 15, N] score of the routed model, [R, 15] AvgAcc as their evaluation reports it, [R, 15, D] accuracy per benchmark)"""
        if router not in s.cache:
            gs, accs, pds = [], [], []
            for r in range(10):
                nm = router + (f'@{r}' if r else ''); fs = [find(s.name, sd, nm, s.tag) for sd in SEEDS]
                if not all(fs): break
                g = np.zeros(s.M.shape, np.float32); acc = np.zeros(len(SEEDS)); pd_ = np.zeros((len(SEEDS), len(s.dnames)))
                for i, f in enumerate(fs):
                    p = pd.read_parquet(f[:-5] + '.picks.parquet'); assert (p.dataset.values == s.dte[i]).all(), f
                    g[i, s.rows[i]] = p.score.values; acc[i] = json.load(open(f))['results']['accuracy']
                    pd_[i] = [p.score.values[s.dte[i] == n].mean() for n in s.dnames]
                    assert abs(acc[i] - pd_[i].mean()) < 1e-6 or abs(acc[i] - 100 * pd_[i].mean()) < 1e-4, (f, acc[i], pd_[i].mean())
                gs.append(g); accs.append(100 * pd_.mean(1)); pds.append(pd_)
            s.cache[router] = (np.stack(gs), np.stack(accs), np.stack(pds)) if gs else None
        return s.cache[router]

    def acc(s, router, view='all15'): r = s.G(router); return float(r[1][:, VIEWS[view]].mean()) if r else np.nan
    def sd(s, router, view='all15'): r = s.G(router); return float(r[1][:, VIEWS[view]].mean(1).std(ddof=1)) if r and len(r[1]) > 1 else np.nan
    def nseeds(s, router): r = s.G(router); return len(r[1]) if r else 0
    def accd(s, router, view='all15'): return 100 * s.G(router)[2][:, VIEWS[view]].mean((0, 1))        # [D]

    def refs(s, view='paper5'):
        """Reference rows, the paper's arithmetic: per-benchmark accuracy averaged over the splits first. random = the expected
        accuracy of a uniformly random choice among the pool's models (the benchmark samples one model per query instead)."""
        sg = 100 * s.single[VIEWS[view]].mean(0); o = 100 * s.orc[VIEWS[view]].mean(0); b = int(sg.mean(0).argmax())
        return dict(best=sg[:, b], best_name=s.models[b], dsoracle=sg.max(1), oracle=o, random=sg.mean(1))

    def ratios(s, a, view='paper5'):
        r = s.refs(view)
        return dict(AvgAcc=float(a.mean()), GainR=float(100 * (a / r['random'] - 1).mean()), GainB=float(100 * (a / r['best'] - 1).mean()), GapO=float(100 * (1 - a / r['oracle']).mean()))

    def boot(s, a, b, view='all15'):
        """[REPS + 1, D] paired difference a - b per benchmark in points (row 0 = the point estimate); b None = a alone"""
        sl = VIEWS[view]; Ga = s.G(a)[0][:, sl]; Gb = s.G(b)[0][:, sl] if b else None; M = s.M[sl]; v = np.zeros((REPS + 1, len(s.dnames)))
        def sw(R, k):
            w = np.full((REPS + 1, R), 1.0 / R, np.float32)
            if R > 1: w[1:] = np.random.RandomState(100 * R + k).multinomial(R, np.ones(R) / R, size=REPS) / R
            return w
        wa = sw(len(Ga), 0); wb = sw(len(Gb), 1) if b else None
        for i in range(len(M)):
            D = wa @ Ga[:, i] - (wb @ Gb[:, i] if b else 0); v += ((s.W * D) @ s.Gm) / np.maximum((s.W * M[i]) @ s.Gm, 1e-9) / len(M)
        return 100 * v

    def diff(s, a, b, view='all15'):
        if s.G(a) is None or (b and s.G(b) is None): return None
        v = s.boot(a, b, view).mean(1); return float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))

    def diffd(s, a, b, view='all15'):
        v = s.boot(a, b, view); return v[0], np.percentile(v[1:], 2.5, axis=0), np.percentile(v[1:], 97.5, axis=0)

    def by_nc(s, router, edges, view='all15'):
        """accuracy of the routed model by the number of pool models that answer the query correctly; bins = [lo, hi] pairs"""
        hit = np.zeros(len(edges)); cnt = np.zeros(len(edges)); R = 0
        for r in range(10):
            nm = router + (f'@{r}' if r else ''); fs = [find(s.name, sd, nm, s.tag) for sd in SEEDS]
            if not all(fs): break
            R += 1
            for i in range(*VIEWS[view].indices(len(SEEDS))):
                sc = pd.read_parquet(fs[i][:-5] + '.picks.parquet').score.values; nc = (s.Yte[i] > 0.5).sum(1)
                for j, (lo, hi) in enumerate(edges): k = (nc >= lo) & (nc <= hi); hit[j] += sc[k].sum(); cnt[j] += k.sum()
        return 100 * hit / np.maximum(cnt, 1), cnt / max(R, 1)


ci = lambda t, star=True: '--' if t is None else f'{t[0]:+.2f} \\,[{t[1]:+.2f}, {t[2]:+.2f}]' + ('$^*$' if star and (t[1] > 0 or t[2] < 0) else '')
f2 = lambda x: '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.2f}'
def write(name, lines):
    os.makedirs(f'{HERE}/tables', exist_ok=True); open(f'{HERE}/tables/{name}.tex', 'w').write('\n'.join(lines) + '\n'); print(f'--- tables/{name}.tex'); print('\n'.join(lines))
def dat(name, cols, rows):
    os.makedirs(f'{HERE}/figures/data', exist_ok=True)
    open(f'{HERE}/figures/data/{name}.dat', 'w').write(' '.join(cols) + '\n' + '\n'.join(' '.join(str(x) for x in r) for r in rows) + '\n')
