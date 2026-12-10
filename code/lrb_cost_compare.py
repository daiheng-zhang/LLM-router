"""Performance-cost setting of LLMRouterBench on the flagship pool: PerfGain, CostSave, ParetoDist (paper, section 3.4).
usage: python lrb_cost_compare.py OUT_MD PREFIX [LRB_OUT_DIR]        e.g. results/r4/cost_compare.md r4a   (after node_cost.sh)
       LRB_COST_POOL=routerbench selects another pool (after node_cost_extra.sh); PREFIX marks the candidate routers.
Configurations of a method = alpha in {0, 0.01, ..., 1}.
  avpro<K>t<top_k>   LLMRouterBench's Avengers-Pro, their code (lrb_cost_avpro.py): alpha = its performance weight.
  every other router has no cost knob of its own; all of them get the same one, Avengers-Pro's balance score per query:
      pick argmax_m  alpha * (s_m - min s) / (max s - min s)  +  (1 - alpha) * (1 - chat_m / max chat)
      s = the router's scores for the query, chat = cost forecast from training data only (lrb_cost_scores.py: mean $ cost of
      the model on the 50 nearest training queries). alpha = 1 is the router as submitted. No constant was tuned.
AvgAcc(theta) = mean over benchmarks of the accuracy on the 30% test part, Cost(theta) = total $ of the routed test queries;
both averaged over splits and router seeds before the metrics are taken (B = best single model = GPT-5):
  PerfGain = max_theta AvgAcc / AvgAcc(B) - 1          CostSave = 1 - min{Cost(theta): AvgAcc(theta) >= AvgAcc(B)} / Cost(B)
  Acc@B$   = max{AvgAcc(theta): Cost(theta) <= Cost(B)}                      (not in the paper: accuracy at GPT-5's budget)
  ParetoDist = mean over the method's configurations of the L1 distance to the nearest point of the Pareto frontier of
      S = all single models + all configurations of all methods here, in min-max normalised (cost, accuracy) over S.
      (The paper does not state its normalisation; the value depends on which methods are in S.)
      LRB_PARETO_SET=a,b,c in the environment adds ParetoDist with S = the single models + the configurations of a, b, c only,
      with intervals: the frontier and the normalisation are recomputed in every bootstrap draw.
Intervals: 1000 bootstrap draws over queries (within benchmark, one draw reused in every split a query is tested in) and over
router seeds; differences are paired on the same draws. theta* and theta-dagger are chosen on the test data, as in the paper."""
import os, sys, json, glob, numpy as np
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, PRE = sys.argv[1], sys.argv[2]; EV = sys.argv[3] if len(sys.argv) > 3 else f'{AR}/hidden/evals/lrb'; CD = f'{EV}/cost'
SEEDS = [42, 999, 2024, 2025, 3407] + list(range(1, 11)); REPS = 1000; A = np.round(np.arange(101) / 100, 2)
VIEWS = {'paper 5': slice(0, 5), 'fresh 10': slice(5, 15), 'all 15': slice(0, 15)}; POOL = os.environ.get('LRB_COST_POOL', 'flagship')
PSET = [n for n in os.environ.get('LRB_PARETO_SET', '').split(',') if n]
T = [dict(np.load(f'{CD}/{POOL}.{s}.test.npz')) for s in SEEDS]; MODELS = [str(m) for m in T[0]['models']]
row, ds, rows = {}, [], []
for t in T:                                   # query identity = md5 of the query text, as in lrb_compare.py
    r = []
    for h, d in zip(t['qhash'], t['dataset']):
        if h not in row: row[h] = len(ds); ds.append(str(d))
        r.append(row[h])
    rows.append(np.array(r))
N = len(ds); ds = np.array(ds); DN = sorted(set(ds)); rng = np.random.RandomState(0); W = np.ones((REPS + 1, N), np.float32)
for d in DN:
    idx = np.where(ds == d)[0]; W[1:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=REPS)


def curve(i, pk):
    """picks [n_conf, n_test] on split i -> (AvgAcc %, total $), each [REPS + 1, n_conf]; draw 0 = the data as they are"""
    t = T[i]; ar = np.arange(pk.shape[1]); G = t['Y'][ar, pk].astype(np.float32); C = t['cost'][ar, pk]; w = W[:, rows[i]]; acc = 0
    for d in DN:
        k = t['dataset'] == d; acc = acc + (w[:, k] @ G[:, k].T) / np.maximum(w[:, k].sum(1, keepdims=True), 1e-9)
    return 100 * acc / len(DN), w.astype(np.float64) @ C.T


def wrap(S, chat):
    lo = S.min(1, keepdims=True); rg = S.max(1, keepdims=True) - lo; p = np.where(rg > 0, (S - lo) / np.where(rg > 0, rg, 1), 1.0)
    cm = chat.max(1, keepdims=True); cs = np.where(cm > 0, 1 - chat / np.where(cm > 0, cm, 1), 1.0)
    return np.stack([np.argmax(S, 1) if a == 1 else np.argmax(a * p + (1 - a) * cs, 1) for a in A])


def seeds_of(pat):
    out = []
    for r in range(10):
        fs = [pat.format(seed=s, r=f'@{r}' if r else '') for s in SEEDS]
        if not all(os.path.exists(f) for f in fs): break
        out.append(fs)
    return out


key = lambda n: (n.rstrip('0123456789t'), int(''.join(c for c in n.split('t')[0] if c.isdigit()) or 0), n)
wnames = sorted({os.path.basename(f).split('.')[2].split('@')[0] for f in glob.glob(f'{CD}/{POOL}.42.*.S.npy')}, key=key)
anames = sorted({os.path.basename(f).split('.')[2].split('@')[0] for f in glob.glob(f'{CD}/{POOL}.42.avpro*.picks.npz')}, key=key)
CUR, chk_w, chk_a = {}, [], []
for n in wnames:
    runs = seeds_of(f'{CD}/{POOL}.{{seed}}.{n}{{r}}.S.npy'); cs = []
    for r, fs in enumerate(runs):
        cr = []
        for i, f in enumerate(fs):
            c = curve(i, wrap(np.load(f), T[i]['chat'])); cr.append(c)
            j = f'{EV}/gte_prompt/{POOL}.{SEEDS[i]}.{n}' + (f'@{r}' if r else '') + '.json'
            if os.path.exists(j):
                x = json.load(open(j))['results']; chk_w.append((n, abs(c[0][0, -1] - x['accuracy']), abs(c[1][0, -1] - x['cost_analysis']['total_cost'])))
        cs.append(cr)
    if cs: CUR[n] = (np.array([[c[0] for c in cr] for cr in cs]), np.array([[c[1] for c in cr] for cr in cs]))      # [R, 15, REPS + 1, 101]
for n in anames:
    runs = seeds_of(f'{CD}/{POOL}.{{seed}}.{n}{{r}}.picks.npz'); cs = []
    for fs in runs:
        cr = []
        for i, f in enumerate(fs):
            z = np.load(f); assert [str(m) for m in z['models']] == MODELS and np.allclose(z['alphas'], A)
            c = curve(i, z['picks'].astype(int)); cr.append(c)
            for a, (acc, cost) in zip(z['check_alpha'], z['check']):
                k = int(round(a * 100)); chk_a.append((abs(c[0][0, k] - acc), abs(c[1][0, k] - cost)))
        cs.append(cr)
    if cs: CUR[n] = (np.array([[c[0] for c in cr] for cr in cs]), np.array([[c[1] for c in cr] for cr in cs]))
SING = [[curve(i, np.full((1, len(rows[i])), j)) for i in range(len(SEEDS))] for j in range(len(MODELS))]
SACC = np.array([[c[0][:, 0] for c in m] for m in SING]); SCOST = np.array([[c[1][:, 0] for c in m] for m in SING])                # [M, 15, REPS + 1]


def sw(R, k):
    w = np.full((REPS + 1, R), 1.0 / R)
    if R > 1: w[1:] = np.random.RandomState(100 * R + k).multinomial(R, np.ones(R) / R, size=REPS) / R
    return w


def view(n, sl, k=0):
    """seed- and split-averaged curve of a method: (acc, cost) [REPS + 1, 101]"""
    a, c = CUR[n]; w = sw(len(a), k)
    return np.einsum('br,rba->ba', w, a[:, sl].mean(1)), np.einsum('br,rba->ba', w, c[:, sl].mean(1))


def metrics(acc, cost, aB, cB):
    pg = 100 * (acc.max(1) / aB - 1); ok = acc >= aB[:, None]
    cs = 100 * (1 - np.where(ok, cost, np.inf).min(1) / cB); cs[~ok.any(1)] = np.nan
    ok = cost <= cB[:, None]; ab = np.where(ok, acc, -np.inf).max(1); ab[~ok.any(1)] = np.nan
    return dict(PerfGain=pg, CostSave=cs, AccAtB=ab)


def ci(v, pm=True):
    if not np.isfinite(v[0]): return 'n/a'
    b = v[1:]; f = np.isfinite(b).mean(); lo, hi = np.percentile(b[np.isfinite(b)], [2.5, 97.5]); s = '+' if pm else ''
    return f'{v[0]:{s}.2f} [{lo:{s}.2f}, {hi:{s}.2f}]' + ('*' if pm and (lo > 0 or hi < 0) else '') + (f' ({100 * f:.0f}% of draws)' if f < 0.995 else '')


def pareto(pts):
    """pts [n, 2] = (cost, acc) -> bool mask of the non-dominated points"""
    c, a = pts[:, 0][:, None], pts[:, 1][:, None]
    return ~((c.T <= c) & (a.T >= a) & ((c.T < c) | (a.T > a))).any(1)


def pareto_set(names, cur, sa, sc):
    """ParetoDist when S = the single models + the configurations of `names`: ({name: [REPS + 1]}, distinct frontier points
    of each name on the data as they are, distinct frontier points in all)"""
    out = {n: np.zeros(REPS + 1) for n in names}; own = np.array([-1] * len(sa) + [i for i in range(len(names)) for _ in A])
    for b in range(REPS + 1):
        pts = np.concatenate([np.c_[sc[:, b], sa[:, b]]] + [np.c_[cur[n][1][b], cur[n][0][b]] for n in names])
        lo, hi = pts.min(0), pts.max(0); Z = (pts - lo) / np.maximum(hi - lo, 1e-12); fr = pareto(pts); d = np.abs(Z[:, None, :] - Z[fr][None]).sum(2).min(1)
        for i, n in enumerate(names): out[n][b] = d[own == i].mean()
        if b == 0: uq = lambda m: len({tuple(np.round(q, 6)) for q in pts[m]}); nf = {n: uq(fr & (own == i)) for i, n in enumerate(names)}; tot = uq(fr)
    return out, nf, tot


def ci4(v, pm=False):
    lo, hi = np.percentile(v[1:], [2.5, 97.5]); s = '+' if pm else ''
    return f'{v[0]:{s}.4f} [{lo:{s}.4f}, {hi:{s}.4f}]' + ('*' if pm and (lo > 0 or hi < 0) else '')


def table(rows_, cols):
    w = [max(len(str(c)), *(len(str(r[i])) for r in rows_)) for i, c in enumerate(cols)]
    f = lambda r: '  '.join(str(x).ljust(w[i]) if i == 0 else str(x).rjust(w[i]) for i, x in enumerate(r))
    return ['```', f(cols)] + [f(r) for r in rows_] + ['```', '']


CAND = [n for n in wnames if n.startswith(PRE)]; BASE = [n for n in wnames if n not in CAND]; ALL = [n for n in CAND + anames + BASE if n in CUR]
FL = POOL == 'flagship'; BS = 'GPT-5' if FL else 'the best single model'; BSC = 'GPT-5\'s cost' if FL else 'the cost of the best single model'
L = [f'# {PRE.rstrip("a")} routers in LLMRouterBench\'s performance-cost setting (flagship pool: 13 models, 10 benchmarks)' if FL else
     f'# Performance-cost setting on the {POOL} pool ({len(MODELS)} models, {len(DN)} benchmarks), candidates {PRE}*', '',
     'Configurations = alpha 0 ... 1 in steps of 0.01. avproKtT = LLMRouterBench\'s Avengers-Pro, their code, K clusters, top_k T (alpha = its performance weight). '
     'Every other router is given the same cost knob, Avengers-Pro\'s balance score applied per query to the router\'s scores and to a nearest-neighbour cost forecast '
     'from the training data (`code/lrb_cost_compare.py`); alpha = 1 is the router as submitted. AvgAcc and total test cost are averaged over splits and router seeds, then: '
     f'PerfGain = best AvgAcc over {BS}; CostSave = saving of the cheapest configuration that is at least as accurate as {BS}; Acc@B$ = best AvgAcc at no more than {BSC}; '
     'ParetoDist = mean normalised L1 distance of the configurations to the Pareto frontier of all single models and all configurations in the table. '
     '95% intervals: bootstrap over queries and router seeds. theta* and theta-dagger are picked on the test data, as the paper defines them.', '',
     *(['Paper (5 seeds): GPT-5 65.96 at $125.60; Avengers-Pro PerfGain +4.0, CostSave +31.7, alpha=1: 68.58 at $132.98, alpha=0: 45.53 at $2.23; '
     'RouteLLM +2.6 / +11.4; GraphRouter +2.8 / -19.7.', ''] if FL else [])]
DUMP = {}
for v, sl in VIEWS.items():
    sa, sc = SACC[:, sl].mean(1), SCOST[:, sl].mean(1); b = int(np.argmax(sa[:, 0])); aB, cB = sa[b], sc[b]
    cur = {n: view(n, sl, k) for k, n in enumerate(ALL)}; met = {n: metrics(*cur[n], aB, cB) for n in ALL}
    pts = np.array([(sc[j, 0], sa[j, 0]) for j in range(len(MODELS))] + [(cur[n][1][0, k], cur[n][0][0, k]) for n in ALL for k in range(len(A))])
    own = ['single'] * len(MODELS) + [n for n in ALL for _ in A]; lo, hi = pts.min(0), pts.max(0); Z = (pts - lo) / (hi - lo); fr = pareto(pts)
    dist = np.abs(Z[:, None, :] - Z[fr][None]).sum(2).min(1); own = np.array(own); uniq = lambda m: len({tuple(np.round(p, 6)) for p in pts[m]})
    L += [f'## {v}: best single = {MODELS[b]}, AvgAcc {aB[0]:.2f}, cost ${cB[0]:.2f}', '']
    R = []
    for n in ALL:
        acc, cost = cur[n]; m = met[n]
        R.append([n, 'candidate' if n in CAND else 'their code' if n in anames else 'baseline', len(CUR[n][0]), f'{acc[0, -1]:.2f}', f'{cost[0, -1]:.1f}',
                  ci(m['PerfGain']), ci(m['CostSave']), ci(m['AccAtB'], False), f'{dist[own == n].mean():.4f}', f'{uniq((own == n) & fr)}'])
    L += table(R, ['router', 'kind', 'seeds', 'AvgAcc a=1', '$ a=1', 'PerfGain %', 'CostSave %', 'Acc@B$', 'ParetoDist', 'on frontier'])
    sf = [MODELS[j] for j in range(len(MODELS)) if fr[j]]
    L += [f'Frontier: {uniq(fr)} distinct points; single models on it: {", ".join(sf) if sf else "none"}.', '']
    refs = [n for n in anames + ['logreg', 'knn160', 'prev_agent'] if n in ALL]
    for mk, lab in (('CostSave', 'CostSave (points)'), ('PerfGain', 'PerfGain (points)'), ('AccAtB', 'Acc@B$ (points)')):
        L += [f'Paired difference in {lab}, row - column:'] + table([[c] + [ci(met[c][mk] - met[r][mk]) for r in refs] for c in CAND], ['router'] + refs)
    ps = None
    if PSET:
        names = [n for n in PSET if n in ALL]; pdist, nf, tot = pareto_set(names, cur, sa, sc); q = lambda x: [float(x[0])] + [float(y) for y in np.percentile(x[1:], [2.5, 97.5])]
        L += [f'ParetoDist with S = the single models and the configurations of {", ".join(names)} only ({tot} distinct frontier points). '
              'Frontier and normalisation are recomputed in every bootstrap draw; the last columns are paired differences, row - column:']
        L += table([[n, ci4(pdist[n]), nf[n]] + ['' if r == n else ci4(pdist[n] - pdist[r], True) for r in names] for n in names], ['router', 'ParetoDist', 'on frontier'] + [f'- {r}' for r in names])
        ps = dict(names=names, frontier_points=tot, on_frontier=nf, dist={n: q(pdist[n]) for n in names},
                  diff={n: {r: q(pdist[n] - pdist[r]) for r in names if r != n} for n in names})
    DUMP[v] = dict(pareto_set=ps, best_single=MODELS[b], singles={MODELS[j]: [float(sa[j, 0]), float(sc[j, 0])] for j in range(len(MODELS))},
                   curves={n: dict(acc=cur[n][0][0].round(4).tolist(), cost=cur[n][1][0].round(4).tolist()) for n in ALL},
                   frontier=sorted({(round(float(p[0]), 4), round(float(p[1]), 4)) for p in pts[fr]}))
L += ['## Checks', '']
if chk_w: L += [f'- alpha = 1 against the final scoring (`compare.md` runs, {len(chk_w)} router x seed x split files): largest difference in AvgAcc '
                f'{max(x[1] for x in chk_w):.3f} points, in cost ${max(x[2] for x in chk_w):.3f}; '
                + '; '.join(f'{n} {max(x[1] for x in chk_w if x[0] == n):.2f}' for n in wnames if any(x[0] == n for x in chk_w)) + ' (routers trained by gradient descent are refitted here, so they need not match exactly).']
if chk_a: L += [f'- Avengers-Pro: offline accuracy and cost against their own `evaluate_routing()` at alpha = 0, 0.5, 0.8, 1 ({len(chk_a)} checks): '
                f'largest difference {max(x[0] for x in chk_a):.4f} points, ${max(x[1] for x in chk_a):.4f}.']
L += ['']
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
json.dump(dict(alphas=A.tolist(), views=DUMP), open(os.path.splitext(OUT)[0] + '.json', 'w'))
