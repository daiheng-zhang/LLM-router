"""Ablation / robustness report for the r3 agent3 router, from the picks of ablate.py -> results/r3/ablation.md
usage: python ablate_report.py [EVAL_DIR] [OUT_MD]
All differences are paired on the same test queries; 95% interval from 1000 bootstrap draws (queries resampled within
benchmark, one draw reused in every split a query is tested in). `*` = interval excludes 0."""
import os, sys, json, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = f'{AR}/hidden/pools'
EV = sys.argv[1] if len(sys.argv) > 1 else f'{AR}/hidden/evals/ablate'; PAPER = f'{AR}/hidden/evals/paper'
OUT = sys.argv[2] if len(sys.argv) > 2 else f'{AR}/results/r3/ablation.md'
J = json.load(open(f'{EV}/jobs.json')); REPS = 1000
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 500); pd.set_option('display.max_colwidth', 80)
pk = lambda n: f'{EV}/{n}_top5.npz'; bp = lambda n: f'{PAPER}/{n}_top5.npz'
BASES = ['best_single', 'knn10', 'knn20', 'knn40', 'knn80', 'knn160', 'cluster16', 'cluster32', 'cluster64', 'cluster128', 'logreg', 'logreg1',
         'logreg3', 'dsroute1', 'dsroute10']


class Pool:
    def __init__(s, name):
        s.name = name; mt = pd.read_parquet(f'{P}/{name}_meta.parquet'); s.Y = np.nan_to_num(np.load(f'{P}/{name}_mats.npz')['Y'], nan=0.0)
        s.grp, s.dnames = pd.factorize(mt.dataset, sort=True); N = len(mt)
        s.sp = {t: np.load(f'{P}/{name}_{t}_splits.npz') for t in ('paper', 'fresh')}
        rng = np.random.RandomState(0); s.W = np.ones((REPS + 1, N), np.float32)
        for g in range(len(s.dnames)):
            idx = np.where(s.grp == g)[0]; s.W[1:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=REPS)
        nc = (s.Y > 0.5).sum(1); s.H = ((nc >= 1) & (nc <= 3)).astype(np.float32); s.Gm = np.eye(len(s.dnames), dtype=np.float32)[s.grp]
        s.cache = {}

    def masks(s, kind):
        if kind == 'lodoall': return np.ones((1, len(s.grp)), np.float32)
        m = s.sp['fresh' if kind == 'fresh' else 'paper']['test']; return (m[:1] if kind == 'lodo' else m).astype(np.float32)

    def keys(s, kind):
        if kind.startswith('lodo'): return [kind]
        return [str(int(x)) for x in s.sp['fresh' if kind == 'fresh' else 'paper']['seeds']]

    def G(s, path, kind='paper'):
        """[S, N] score of the top-1 pick on each split's test rows (0 elsewhere); None if the picks are missing"""
        k = (path, kind)
        if k not in s.cache:
            s.cache[k] = None
            if os.path.exists(path):
                z = np.load(path); M = s.masks(kind); g = np.zeros(M.shape, np.float32)
                for i, key in enumerate(s.keys(kind)):
                    te = np.where(M[i] > 0)[0]; g[i, te] = s.Y[te, z[f'{s.name}_{key}'][:, 0].astype(int)]
                s.cache[k] = g
        return s.cache[k]

    def acc_splits(s, g, kind):
        M = s.masks(kind); return 100 * np.array([((g[i] @ s.Gm) / (M[i] @ s.Gm)).mean() for i in range(len(M))], dtype=np.float64)

    def acc(s, g, kind='paper'): return float(s.acc_splits(g, kind).mean())

    def hard(s, g, kind='paper'):
        M = s.masks(kind); return float(100 * np.mean([((g[i] > 0.5) * s.H).sum() / (M[i] * s.H).sum() for i in range(len(M))]))

    def per_ds(s, D, M):   # [REPS+1, n_benchmarks]: mean over splits of the per-benchmark mean of D
        return np.mean([((s.W * D[i]) @ s.Gm) / np.maximum((s.W * M[i]) @ s.Gm, 1e-9) for i in range(len(M))], 0)

    def diff(s, a, b, kind='paper', hard=False, by_ds=False, M=None):
        M = s.masks(kind) if M is None else M
        if hard:
            v = np.mean([(s.W * (((a[i] > .5).astype(np.float32) - (b[i] > .5)) * s.H)).sum(1) / (s.W * M[i] * s.H).sum(1) for i in range(len(M))], 0)
        else:
            v = s.per_ds(a - b, M)
            if by_ds: return [(100 * v[0, j], 100 * np.percentile(v[1:, j], 2.5), 100 * np.percentile(v[1:, j], 97.5)) for j in range(v.shape[1])]
            v = v.mean(1)
        return 100 * v[0], 100 * np.percentile(v[1:], 2.5), 100 * np.percentile(v[1:], 97.5)


fmt = lambda t: f'{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]' + ('*' if t[1] > 0 or t[2] < 0 else '')
S, F = Pool('small'), Pool('flagship'); POOLS = ((S, 'sm', 'dsroute10'), (F, 'fl', 'cluster32'))
L = ['# r3 agent3 router: ablation and robustness (hidden pools)', '',
     'Paper protocol unless noted: 70/30 x 5 seeds, router refit per split; sm = 20 small models / 15 benchmarks, fl = unseen flagship pool '
     '(13 models / 10 benchmarks). AvgAcc in %, differences in points, paired, 95% bootstrap interval, `*` = interval excludes 0. '
     'Strongest baseline: dsroute10 on sm, k-means K=32 on fl. Code: `code/r3a3_variants.py`, `code/ablate*.py`.', '']


def table(title, rows, note=None):
    global L
    L += [f'## {title}', '```', pd.DataFrame(rows).round(2).to_string(index=False), '```'] + ([note] if note else []) + ['']


def row(label, path, kind='paper', vs_full=True, strongest=True):
    r = {'variant': label}
    for pl, t, sb in POOLS:
        g = pl.G(path, kind)
        if g is None: r[f'{t} AvgAcc'] = np.nan; continue
        r[f'{t} AvgAcc'] = pl.acc(g, kind)
        if pl is S: r['sm hard@1'] = pl.hard(g, kind)
        if vs_full: r[f'{t} - full'] = fmt(pl.diff(g, pl.G(pk('abl.full')), kind))
        if strongest: r[f'{t} - {sb}'] = fmt(pl.diff(g, pl.G(bp(sb)), kind))
    return r


# ---- 0. the variant file reproduces the submission
m = []
for pl, t, _ in POOLS:
    a, b = np.load(pk('abl.full')), np.load(bp('r3a3'))
    m.append(f"{t} {100 * np.mean(np.concatenate([a[f'{pl.name}_{k}'][:, 0] == b[f'{pl.name}_{k}'][:, 0] for k in pl.keys('paper')])):.2f}%")
L += [f"Check: `r3a3_variants.Router()` vs the scored submission, identical top-1 picks: {', '.join(m)}; "
      f"AvgAcc sm {S.acc(S.G(pk('abl.full'))):.2f} / fl {F.acc(F.G(pk('abl.full'))):.2f}.", '']

# ---- 1. components
LAB = [('abl.full', 'full = 0.5 DCR{h},{h,c},{h,c,adv} + 0.5 k-means'), ('abl.dcr_only', 'DCR only (no k-means expert)'),
       ('abl.cluster_only', 'k-means expert only (4 x K=32)'), ('abl.h', 'DCR{h} + k-means'), ('abl.hc', 'DCR{h,c} + k-means'),
       ('abl.hca', 'DCR{h,c,adv} + k-means'), ('abl.ha', 'DCR{h,adv} + k-means'), ('abl.h+hc', 'DCR{h},{h,c} + k-means (no adv)'),
       ('abl.dcr_h', 'DCR{h} only'), ('abl.dcr_hc', 'DCR{h,c} only'), ('abl.dcr_hca', 'DCR{h,c,adv} only'),
       ('abl.no_h', 'no difficulty h (c, adv kept) + k-means'), ('abl.prior+cluster', 'benchmark prior + k-means (no h, c, adv)'),
       ('abl.prior_only', 'benchmark prior only'), ('abl.pooled_slopes', 'slopes shared across benchmarks (l2 = 1e4)'),
       ('abl.free_slopes', 'slopes free per benchmark (l2 = 1e-4)')]
rows = [row(l, pk(n)) for n, l in LAB] + [row(f'baseline {b}', bp(b)) for b in ('dsroute10', 'cluster64', 'cluster32', 'knn80', 'best_single')]
table('1. Components', rows, 'h = neighbourhood difficulty, c = neighbourhood log-tokens, adv = local per-model advantage; DCR = per-benchmark '
      'logistic curves on those, mixed by the benchmark posterior.')

CH = [('abl.prior_only', 'benchmark prior only'), ('abl.dcr_h', '+ difficulty h'), ('abl.dcr_hc', '+ effort c'), ('abl.dcr_hca', '+ local advantage adv'),
      ('abl.dcr_only', 'average of {h},{h,c},{h,c,adv} (= DCR)'), ('abl.full', '+ k-means expert (= full)')]
rows = []
for i, (n, l) in enumerate(CH):
    r = {'step': l}
    for pl, t, _ in POOLS:
        g = pl.G(pk(n)); r[f'{t} AvgAcc'] = pl.acc(g)
        if pl is S: r['sm hard@1'] = pl.hard(g)
        if i:
            r[f'{t} vs previous'] = fmt(pl.diff(g, pl.G(pk(CH[i - 1][0])))); r[f'{t} vs prior only'] = fmt(pl.diff(g, pl.G(pk(CH[0][0]))))
            if pl is S: r['sm hard@1 vs prior only'] = fmt(pl.diff(g, pl.G(pk(CH[0][0])), hard=True))
    rows.append(r)
table('1b. Building the router up one piece at a time', rows)

# ---- 2. where the benchmark posterior comes from
LAB = [('abl.full', 'TF-IDF of the full prompt (submission)'), ('post.text', 'TF-IDF of the question text (no template)'),
       ('post.emb', 'logistic regression on the embedding'), ('post.single', 'no benchmark conditioning'),
       ('abl.dcr_only', 'DCR only: TF-IDF prompt'), ('post.text_dcr', 'DCR only: TF-IDF question text'),
       ('post.emb_dcr', 'DCR only: embedding'), ('post.single_dcr', 'DCR only: no benchmark conditioning')]
table('2. Benchmark posterior P(benchmark | query)', [row(l, pk(n)) for n, l in LAB])

# ---- 3. one hyper-parameter at a time
rows = [row('full (k=80, k2=20, C=10, K=32, w=0.5, n_km=4, l2=l2c=alpha=1)', pk('abl.full'), vs_full=False)]
rows += [row(n.split('.', 1)[1], pk(n)) for n in J if J[n]['group'] == 'sweep']
table('3. One hyper-parameter at a time', rows)

# ---- 4. all hyper-parameters jittered at once
names = [n for n in J if J[n]['group'] == 'pert' and os.path.exists(pk(n))]; rows = []
for pl, t, sb in POOLS if names else ():
    best = max(pl.acc(pl.G(bp(b))) for b in BASES); g = [pl.G(pk(n)) for n in names]
    a = np.array([pl.acc(x) for x in g]); df = [pl.diff(x, pl.G(pk('abl.full'))) for x in g]; ds = [pl.diff(x, pl.G(bp(sb))) for x in g]
    w = int(a.argmin())
    rows.append({'pool': t, 'n': len(names), 'full': pl.acc(pl.G(pk('abl.full'))), 'min': a.min(), 'median': np.median(a), 'max': a.max(),
                 'best baseline': best, 'above every baseline': int((a > best).sum()), 'strongest': sb, 'CI > 0 vs strongest': sum(d[1] > 0 for d in ds),
                 'sig. worse than full': sum(d[2] < 0 for d in df), 'sig. better than full': sum(d[1] > 0 for d in df),
                 'worst draw': f"{names[w]} {json.dumps(J[names[w]]['kw'])}"})
table('4. All nine hyper-parameters jittered at once (each x log-uniform[0.5, 2], 30 draws)', rows)

# ---- 5. ctx seed (k-means initialisation; the rest is deterministic)
rows = [row('seed 0 (submission)', pk('abl.full'), vs_full=False)] + [row(f'seed {n[-1]}', pk(n)) for n in J if J[n]['group'] == 'seed']
sd = [pk('abl.full')] + [pk(n) for n in J if J[n]['group'] == 'seed']
rows.append({'variant': 'mean of the 5 seeds', **{f'{t} AvgAcc': float(np.mean([pl.acc(pl.G(x)) for x in sd])) for pl, t, _ in POOLS},
             'sm hard@1': float(np.mean([S.hard(S.G(x)) for x in sd]))})
table('5. Random seed of the router (k-means initialisation; everything else is deterministic)', rows)

# ---- 6. fresh splits
rows = []
for n in [x for x in J if J[x]['group'] == 'fresh']:
    r = {'router': n.split('.', 1)[1]}
    for pl, t, _ in POOLS:
        g, f = pl.G(pk(n), 'fresh'), pl.G(pk('fresh.full'), 'fresh')
        if g is None or f is None: continue
        a = pl.acc_splits(g, 'fresh'); r[f'{t} AvgAcc'] = float(a.mean()); r[f'{t} sd'] = float(a.std(ddof=1))
        if pl is S: r['sm hard@1'] = pl.hard(g, 'fresh')
        if n != 'fresh.full':
            r[f'{t} full - row'] = fmt(pl.diff(f, g, 'fresh')); r[f'{t} splits won'] = f"{int((pl.acc_splits(f, 'fresh') > a).sum())}/{len(a)}"
    rows.append(r)
table('6. Ten fresh 70/30 splits (seeds 1-10, same split function as the paper; nothing was tuned or selected on them)', rows,
      'full - row: paired difference of the submission over that router; splits won = splits where the submission is ahead.')

PAIR = {'full': ('abl.full', 0), 'dcr_only': ('abl.dcr_only', 0), 'cluster_only': ('abl.cluster_only', 0), 'post_emb': ('post.emb', 0)}
both = lambda pl, n: (lambda a, b: None if a is None or b is None else np.concatenate([a, b]))(
    pl.G(pk(PAIR[n][0]) if n in PAIR else bp(n)), pl.G(pk(f'fresh.{n}'), 'fresh'))
rows = []
for n in [x.split('.', 1)[1] for x in J if J[x]['group'] == 'fresh']:
    r = {'router': n}
    for pl, t, _ in POOLS:
        M = np.concatenate([pl.masks('paper'), pl.masks('fresh')]); g, f = both(pl, n), both(pl, 'full')
        if g is None: continue
        a = 100 * np.array([((g[i] @ pl.Gm) / (M[i] @ pl.Gm)).mean() for i in range(len(M))], dtype=np.float64)
        fa = 100 * np.array([((f[i] @ pl.Gm) / (M[i] @ pl.Gm)).mean() for i in range(len(M))], dtype=np.float64); r[f'{t} AvgAcc'] = float(a.mean())
        if n != 'full':
            d = fa - a; hw = 2.145 * d.std(ddof=1) / np.sqrt(len(d))     # t(14 df): spread of the difference between splits
            r[f'{t} full - row'] = fmt(pl.diff(f, g, M=M)); r[f'{t} t-int. over splits'] = fmt((d.mean(), d.mean() - hw, d.mean() + hw))
            r[f'{t} splits won'] = f'{int((fa > a).sum())}/{len(a)}'
    rows.append(r)
table('6b. All 15 splits pooled (5 paper seeds + 10 fresh)', rows,
      'full - row: bootstrap over queries (splits fixed). t-int. over splits: mean +- 2.145 sd/sqrt(15) of the per-split difference; it also '
      'carries the split-assignment noise (splits share queries, so it is approximate).')

# ---- 7. less training data
for pl, t, _ in POOLS:
    tab = {}; lines = []
    for fr in ('1.0', '0.5', '0.25', '0.1'):
        col = {}; gs = {}
        for n in ['full', 'dcr_only', 'cluster_only', 'best_single', 'dsroute1', 'dsroute10', 'knn20', 'knn40', 'knn80', 'cluster8', 'cluster16', 'cluster32', 'cluster64']:
            path = (pk(f'abl.{n}') if n in ('full', 'dcr_only', 'cluster_only') else bp(n)) if fr == '1.0' else pk(f'frac{fr}.{n}')
            g = pl.G(path); col[n] = pl.acc(g) if g is not None else np.nan; gs[n] = g
        tab[f'{int(float(fr) * 100)}%'] = col
        bl = {k: v for k, v in col.items() if k not in ('full', 'dcr_only', 'cluster_only') and v == v}
        if gs['full'] is not None and bl:
            b = max(bl, key=bl.get); lines.append(f"{int(float(fr) * 100)}%: full - {b} = {fmt(pl.diff(gs['full'], gs[b]))}")
    L += [f'## 7{"ab"[pl is F]}. Less training data, {pl.name} pool (share of each benchmark\'s 70% training part kept; AvgAcc, 5 seeds)', '```',
          pd.DataFrame(tab).round(2).to_string(), '', 'paired, submission minus the best baseline at that size:'] + lines + ['```', '']

# ---- 8. leave one benchmark out
rows = []
for n in [x for x in J if J[x]['group'] == 'lodo']:
    r = {'router': n.split('.', 1)[1]}
    for pl, t, _ in POOLS:
        g, f, b = pl.G(pk(n), 'lodo'), pl.G(pk('lodo.full'), 'lodo'), pl.G(pk('lodo.best_single'), 'lodo')
        if g is None: continue
        r[f'{t} AvgAcc'] = pl.acc(g, 'lodo')
        if b is not None and n != 'lodo.best_single': r[f'{t} - best_single'] = fmt(pl.diff(g, b, 'lodo'))
        if f is not None and n != 'lodo.full': r[f'{t} full - row'] = fmt(pl.diff(f, g, 'lodo'))
    rows.append(r)
table('8. Leave one benchmark out (seed-42 split; each benchmark is routed by a router fitted without it)', rows)

rows = []
for n in [x for x in J if J[x]['group'] == 'lodoall']:
    r = {'router': n.split('.', 1)[1]}
    for pl, t, _ in POOLS:
        g, f, b = pl.G(pk(n), 'lodoall'), pl.G(pk('lodoall.full'), 'lodoall'), pl.G(pk('lodoall.best_single'), 'lodoall')
        if g is None: continue
        r[f'{t} AvgAcc'] = pl.acc(g, 'lodoall')
        if b is not None and n != 'lodoall.best_single': r[f'{t} - best_single'] = fmt(pl.diff(g, b, 'lodoall'))
        if f is not None and n != 'lodoall.full': r[f'{t} full - row'] = fmt(pl.diff(f, g, 'lodoall'))
    rows.append(r)
table('8b. Leave one benchmark out, no split (fit on all queries of the other benchmarks, route every query of the held-out one)', rows)

# ---- 9. where the gain comes from
for pl, t, sb in POOLS:
    f = pl.G(pk('abl.full')); cols = {f'full - {b}': pl.diff(f, pl.G(bp(b)), by_ds=True) for b in ([sb, 'cluster64'] if pl is S else [sb, 'dsroute10'])}
    cols['DCR only - k-means only'] = pl.diff(pl.G(pk('abl.dcr_only')), pl.G(pk('abl.cluster_only')), by_ds=True)
    tab = pd.DataFrame({k: [fmt(x) for x in v] for k, v in cols.items()}, index=pl.dnames)
    tab.insert(0, 'full acc', [100 * float(np.mean([f[i][(pl.grp == j) & (pl.masks('paper')[i] > 0)].mean() for i in range(len(f))])) for j in range(len(pl.dnames))])
    tab.insert(0, 'n test', [int(((pl.grp == j) & (pl.masks('paper')[0] > 0)).sum()) for j in range(len(pl.dnames))])
    L += [f'## 9{"ab"[pl is F]}. Per benchmark, {pl.name} pool (5 seeds)', '```', tab.round(2).to_string(), '```', '']

# ---- 10. random half of the model pool
rows = []; HB = ['best_single', 'dsroute1', 'dsroute10', 'knn80', 'cluster16', 'cluster32', 'cluster64']
for ms in range(5):
    r = {'subset': ms}
    for pl, t, sb in POOLS:
        f = pl.G(pk(f'half{ms}.full')); bl = {b: pl.G(pk(f'half{ms}.{b}')) for b in HB}
        if f is None or any(v is None for v in bl.values()): continue
        ac = {b: pl.acc(v) for b, v in bl.items()}; top = max((b for b in HB if b != 'best_single'), key=ac.get)
        r.update({f'{t} models': len(np.unique(np.load(pk(f'half{ms}.best_single'))[f'{pl.name}_42'])) and len(pl.Y[0]) // 2, f'{t} best single': ac['best_single'],
                  f'{t} full': pl.acc(f), f'{t} DCR only': pl.acc(pl.G(pk(f'half{ms}.dcr_only'))), f'{t} k-means only': pl.acc(pl.G(pk(f'half{ms}.cluster_only'))),
                  f'{t} best baseline': f'{top} {ac[top]:.2f}', f'{t} full - best baseline': fmt(pl.diff(f, bl[top])), f'{t} full - {sb}': fmt(pl.diff(f, bl[sb]))})
    rows.append(r)
table('10. Random half of the model pool (5 draws; 10 of 20 small models, 6 of 13 flagship models; 5 seeds)', rows,
      'best baseline = the highest of dsroute1/10, knn80, k-means 16/32/64 on that sub-pool, chosen after the fact.')

missing = [n for n in J if not os.path.exists(pk(n))]
if missing: L += [f'Missing jobs ({len(missing)}): ' + ', '.join(missing), '']
os.makedirs(os.path.dirname(OUT), exist_ok=True); open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
