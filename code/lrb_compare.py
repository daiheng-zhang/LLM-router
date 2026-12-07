"""Final scoring of a search round from runs inside LLMRouterBench's pipeline (node_lrb.sh, one embedding tag).
usage: python lrb_compare.py OUT_MD PREFIX [LRB_OUT_DIR] [TAG]        e.g. results/r4/compare.md r4a
Candidates = methods whose name starts with PREFIX. Baselines = LLMRouterBench's own Avengers (avengersK), our simple
routers and prev_agent (the router of an earlier search, which the agents had as a baseline). Every method is averaged over the router seeds found (<name>, <name>@1, ...). Paired differences: 1000 bootstrap
draws over queries (within benchmark, one draw reused in every split a query is tested in) and over the seeds of both routers.
Criterion fixed before the search (harness/prompt_template.md): a candidate wins only if its interval against the best
baseline, picked after the fact, lies above 0 on the 10 fresh splits of the small pool AND on the flagship pool."""
import os, sys, json, glob, hashlib, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, PRE = sys.argv[1], sys.argv[2]; EV = sys.argv[3] if len(sys.argv) > 3 else f'{AR}/hidden/evals/lrb'; TAG = sys.argv[4] if len(sys.argv) > 4 else 'gte_prompt'
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 500); pd.set_option('display.max_colwidth', 80)
SEEDS = [42, 999, 2024, 2025, 3407] + list(range(1, 11)); REPS = 1000
VIEWS = {'seed 42': slice(0, 1), 'paper 5': slice(0, 5), 'fresh 10': slice(5, 15), 'all 15': slice(0, 15)}      # seed 42: its small-pool test queries were never shown to the agents
names = sorted({os.path.basename(f).split('.')[2].split('@')[0] for f in glob.glob(f'{EV}/{TAG}/small.42.*.picks.parquet')},
               key=lambda n: (n.rstrip('0123456789'), int(''.join(c for c in n if c.isdigit()) or 0)))
CAND = [n for n in names if n.startswith(PRE)]; AV = [n for n in names if n.startswith('avengers')]
BASE = AV + [n for n in names if n not in CAND + AV and not n.startswith('r')]
PAPER = {'small': 'Avengers 71.94 | MODEL-SAT 71.88 | EmbedLLM 71.24 | GraphRouter 70.29 | Best Single 68.01 | Dataset Oracle 73.10',
         'flagship': 'Avengers-Pro (a=1) 68.58 | GraphRouter 67.79 | RouteLLM 67.67 | Best Single (GPT-5) 65.96 | Dataset Oracle 69.16'}


class Pool:
    def __init__(s, name):
        s.name = name; s.cache = {}; s.row = {}; ds = []; s.rows = []
        for sd in SEEDS:      # query identity = hash of the query text in their test file; their evaluation keeps that file's order
            r = []
            for l in open(f'{EV}/data/{name}/seed{sd}_split0.7/test.jsonl'):
                x = json.loads(l); k = hashlib.md5(x['query'].encode()).hexdigest()
                if k not in s.row: s.row[k] = len(ds); ds.append(x['dataset'])
                r.append(s.row[k])
            s.rows.append(np.array(r))
        N = len(ds); s.ds = np.array(ds); s.grp, s.dnames = pd.factorize(s.ds, sort=True); s.M = np.zeros((len(SEEDS), N), np.float32)
        for i, r in enumerate(s.rows): s.M[i, r] = 1
        rng = np.random.RandomState(0); s.W = np.ones((REPS + 1, N), np.float32)
        for g in range(len(s.dnames)):
            idx = np.where(s.grp == g)[0]; s.W[1:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=REPS)
        s.Gm = np.eye(len(s.dnames), dtype=np.float32)[s.grp]

    def G(s, router):
        """([R, 15, N] score of the routed model, [R, 15] AvgAcc as their evaluation reports it) over the complete router seeds"""
        if router not in s.cache:
            gs, accs = [], []
            for r in range(10):
                nm = router + (f'@{r}' if r else ''); fs = [f'{EV}/{TAG}/{s.name}.{sd}.{nm}.json' for sd in SEEDS]
                if not all(os.path.exists(f) for f in fs): break
                g = np.zeros(s.M.shape, np.float32); acc = np.zeros(len(SEEDS))
                for i, f in enumerate(fs):
                    p = pd.read_parquet(f[:-5] + '.picks.parquet'); assert (p.dataset.values == s.ds[s.rows[i]]).all(), f
                    g[i, s.rows[i]] = p.score.values; acc[i] = json.load(open(f))['results']['accuracy']
                gs.append(g); accs.append(acc)
            s.cache[router] = (np.stack(gs), np.stack(accs)) if gs else None
        return s.cache[router]

    def acc(s, router, sl): r = s.G(router); return float(r[1][:, sl].mean()) if r else np.nan

    def diff(s, a, b, sl):
        Ga, Gb, M = a[0][:, sl], b[0][:, sl], s.M[sl]; v = np.zeros(REPS + 1)
        def sw(R, k):
            w = np.full((REPS + 1, R), 1.0 / R, np.float32)
            if R > 1: w[1:] = np.random.RandomState(100 * R + k).multinomial(R, np.ones(R) / R, size=REPS) / R
            return w
        wa, wb = sw(len(Ga), 0), sw(len(Gb), 1)
        for i in range(len(M)):
            D = wa @ Ga[:, i] - wb @ Gb[:, i]; v += (((s.W * D) @ s.Gm) / np.maximum((s.W * M[i]) @ s.Gm, 1e-9)).mean(1) / len(M)
        return 100 * v[0], 100 * np.percentile(v[1:], 2.5), 100 * np.percentile(v[1:], 97.5)


fmt = lambda t: f'{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]' + ('*' if t[1] > 0 or t[2] < 0 else '')
L = [f'# {PRE.rstrip("a")} search: final scoring inside LLMRouterBench\'s pipeline ({TAG})', '',
     'Every number comes from LLMRouterBench\'s adaptor (data, 70/30 splits) and the evaluation of its `simple_cluster_router.py`; avengersK = its own Avengers '
     'router, prev_agent = the router of an earlier search that the agents had as a baseline. Splits: the paper\'s 5 seeds and 10 fresh ones; methods are averaged over the router seeds listed. AvgAcc in %. '
     'Criterion fixed before the search: a candidate wins only if its paired interval against the best baseline, picked after the fact, '
     'lies above 0 on the 10 fresh splits of the small pool and on the flagship pool (all 15 splits).', '']
win = {c: [] for c in CAND}
for pl in (Pool('small'), Pool('flagship')):
    title = '20 small models, 15 benchmarks' if pl.name == 'small' else '13 flagship models, 10 benchmarks, never seen by the agents'
    rows = [dict(router=n, kind='candidate' if n in CAND else 'their code' if n in AV else 'baseline',
                 **{v: pl.acc(n, sl) for v, sl in VIEWS.items()}, seeds=len(pl.G(n)[0]) if pl.G(n) else 0,
                 sd_seeds=float(pl.G(n)[1].mean(1).std(ddof=1)) if pl.G(n) and len(pl.G(n)[0]) > 1 else np.nan) for n in CAND + BASE]
    L += [f'## {pl.name} pool ({title}): AvgAcc', '```', pd.DataFrame(rows).round(2).to_string(index=False), '```', f'Reported in the paper (same 5 seeds): {PAPER[pl.name]}', '']
    bl = {b: pl.G(b) for b in BASE if pl.G(b)}; rows = []; full = {v: {} for v in VIEWS}
    for c in CAND:
        a = pl.G(c)
        if a is None: continue
        for v, sl in VIEWS.items():
            ac = {b: g[1][:, sl].mean() for b, g in bl.items()}; top = max(ac, key=ac.get); d = {b: pl.diff(a, g, sl) for b, g in bl.items()}
            rows.append({'router': c, 'splits': v, 'AvgAcc': float(a[1][:, sl].mean()), 'best baseline': f'{top} {ac[top]:.2f}', 'router - best': fmt(d[top]),
                         'CI>0 vs': f'{sum(x[1] > 0 for x in d.values())}/{len(d)}', 'CI<0 vs': f'{sum(x[2] < 0 for x in d.values())}/{len(d)}',
                         **{f'- {av}': fmt(d[av]) for av in AV if av in d}})
            if c in win and v == ('fresh 10' if pl.name == 'small' else 'all 15'): win[c].append((pl.name, v, top, d[top]))
            full[v][c] = {x: fmt(y) for x, y in d.items()}
    L += [f'## {pl.name} pool: paired difference to the best baseline (picked after the fact) and to their Avengers', '```', pd.DataFrame(rows).round(2).to_string(index=False), '```', '']
    for v in VIEWS: L += [f'## {pl.name} pool: paired difference to every baseline, {v}', '```', pd.DataFrame(full[v]).to_string(), '```', '']
L += ['## Verdict (criterion fixed before the search)', '```']
for c, w in win.items():
    ok = len(w) == 2 and all(x[3][1] > 0 for x in w)
    L.append(f"{c}: {'WIN' if ok else 'no win'}  |  " + '  |  '.join(f'{p} {v}: {fmt(d)} vs {top}' for p, v, top, d in w))
L += ['```', '']
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
