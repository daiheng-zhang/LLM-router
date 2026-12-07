"""Embedding study report from the runs inside LLMRouterBench's pipeline (node_lrb.sh) -> results/r3/embedding.md
usage: python emb_report.py [LRB_OUT_DIR] [OUT_MD]
AvgAcc is the `accuracy` their evaluation writes; differences are paired on the per-query scores their evaluation computes,
95% interval from 1000 bootstrap draws (queries resampled within benchmark, one draw reused in every split a query is
tested in). `*` = interval excludes 0."""
import os, sys, json, hashlib, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = sys.argv[1] if len(sys.argv) > 1 else f'{AR}/hidden/evals/lrb'; OUT = sys.argv[2] if len(sys.argv) > 2 else f'{AR}/results/r3/embedding.md'
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 500); pd.set_option('display.max_colwidth', 80)
TAGS = [t for t in ('q3_query', 'q3_prompt', 'gte_query', 'gte_prompt') if os.path.isdir(f'{EV}/{t}')]; REPS = 1000
SEEDS = [42, 999, 2024, 2025, 3407] + list(range(1, 11)); P5, ALL = slice(0, 5), slice(0, 15)       # the paper's seeds, then 10 fresh ones
_all = sorted({f.split('.')[2] for t in TAGS for f in os.listdir(f'{EV}/{t}') if f.endswith('.picks.parquet')} - {'agent3'},
              key=lambda n: (n.rstrip('0123456789'), int(''.join(c for c in n if c.isdigit()) or 0)))
AV = [n for n in _all if n.startswith('avengers')]      # LLMRouterBench's own router
ROUTERS = ['agent3'] + [n for n in _all if n not in AV]
PAPER = {'small': 'Avengers 71.94 | MODEL-SAT 71.88 | EmbedLLM 71.24 | GraphRouter 70.29 | RouterDC 61.33 | Best Single 68.01 | Dataset Oracle 73.10',
         'flagship': 'Avengers-Pro (a=1) 68.58 | GraphRouter 67.79 | RouteLLM 67.67 | Best Single (GPT-5) 65.96 | Dataset Oracle 69.16'}


class Pool:
    def __init__(s, name):
        s.name = name; s.cache = {}; s.missing = []; s.row = {}; ds = []; s.rows = []
        for sd in SEEDS:      # query identity = hash of the query text in their test file; their evaluation keeps that file's order
            it = [json.loads(l) for l in open(f'{EV}/data/{name}/seed{sd}_split0.7/test.jsonl')]; r = []
            for x in it:
                k = hashlib.md5(x['query'].encode()).hexdigest()
                if k not in s.row: s.row[k] = len(ds); ds.append(x['dataset'])
                r.append(s.row[k])
            s.rows.append(np.array(r))
        N = len(ds); s.ds = np.array(ds); s.grp, s.dnames = pd.factorize(s.ds, sort=True); s.M = np.zeros((len(SEEDS), N), np.float32)
        for i, r in enumerate(s.rows): s.M[i, r] = 1
        rng = np.random.RandomState(0); s.W = np.ones((REPS + 1, N), np.float32)
        for g in range(len(s.dnames)):
            idx = np.where(s.grp == g)[0]; s.W[1:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=REPS)
        s.Gm = np.eye(len(s.dnames), dtype=np.float32)[s.grp]

    def G(s, tag, router):
        """([15, N] score of the routed model on each split's test queries, [15] AvgAcc as their evaluation reports it); None if a run is missing"""
        if (tag, router) not in s.cache:
            g = np.zeros(s.M.shape, np.float32); acc = np.zeros(len(SEEDS)); ok = True
            for i, sd in enumerate(SEEDS):
                f = f'{EV}/{tag}/{s.name}.{sd}.{router}.json'
                if not os.path.exists(f): ok = False; s.missing.append(f'{tag}/{os.path.basename(f)}'); continue
                p = pd.read_parquet(f[:-5] + '.picks.parquet'); assert (p.dataset.values == s.ds[s.rows[i]]).all(), f
                g[i, s.rows[i]] = p.score.values; acc[i] = json.load(open(f))['results']['accuracy']
                assert abs(acc[i] - 100 * ((g[i] @ s.Gm) / (s.M[i] @ s.Gm)).mean()) < 1e-3, f
            s.cache[(tag, router)] = (g, acc) if ok else None
        return s.cache[(tag, router)]

    def acc(s, tag, router, sl): r = s.G(tag, router); return float(r[1][sl].mean()) if r else np.nan

    def diff(s, a, b, sl):
        D, M = (a[0] - b[0])[sl], s.M[sl]
        v = np.mean([((s.W * D[i]) @ s.Gm) / np.maximum((s.W * M[i]) @ s.Gm, 1e-9) for i in range(len(M))], 0).mean(1)
        return 100 * v[0], 100 * np.percentile(v[1:], 2.5), 100 * np.percentile(v[1:], 97.5)


fmt = lambda t: f'{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]' + ('*' if t[1] > 0 or t[2] < 0 else '')
L = ['# r3 agent3 router under the paper\'s embedding, run inside LLMRouterBench\'s own pipeline (hidden pools)', '',
     'The LLMRouterBench paper embeds the full prompt with gte-Qwen2-7B-instruct; our search and all earlier scoring used '
     'Qwen3-Embedding-4B of the question text. Here every number comes from LLMRouterBench\'s code, unchanged: its adaptor writes the data and the '
     '70/30 split (`avengerspro_adaptor`), and the main program of its `simple_cluster_router.py` loads them, routes the test queries and scores them. '
     'avengersK rows are its Avengers router as is (shipped small-model config, K clusters). agent3\'s submitted router and our simple baselines '
     'are plugged into the same program by replacing two methods (model building and the per-query choice; `code/lrb_pipeline.py`). '
     'Its embedding API is not reachable from here, so the embeddings are computed locally (`code/embed_alt.py`) and passed through its embedding cache. '
     'Four embeddings: q3 = Qwen3-Embedding-4B, gte = gte-Qwen2-7B-instruct; query = question text, prompt = full prompt. gte_prompt is the paper\'s setting. '
     'agent3 was designed on q3_query and is not changed. AvgAcc in %, 70/30 splits: the paper\'s 5 seeds, and those plus 10 fresh ones (seeds 1-10).', '']
summ = []
for pl in (Pool('small'), Pool('flagship')):
    title = '20 small models, 15 benchmarks' if pl.name == 'small' else '13 flagship models, 10 benchmarks'
    for sl, what in ((P5, 'the paper\'s 5 seeds'), (ALL, 'all 15 splits')):
        tab = pd.DataFrame({t: {r: pl.acc(t, r, sl) for r in ROUTERS + AV} for t in TAGS})
        L += [f'## {pl.name} pool ({title}): AvgAcc on {what}', '```', tab.round(2).to_string(), '```']
        if sl is P5: L += [f'Reported in the paper (gte_prompt, same 5 seeds): {PAPER[pl.name]}']
        L += ['']
    for t in TAGS:
        a = pl.G(t, 'agent3')
        if a is None: continue
        r = {'pool': pl.name, 'embedding': t}
        for sl, k in ((P5, '5 seeds'), (ALL, '15 splits')):
            bl = {b: pl.G(t, b) for b in ROUTERS[1:] if pl.G(t, b) is not None}; ac = {b: g[1][sl].mean() for b, g in bl.items()}
            top = max(ac, key=ac.get); d = {b: pl.diff(a, g, sl) for b, g in bl.items()}
            r.update({f'agent3 ({k})': float(a[1][sl].mean()), f'best baseline ({k})': f'{top} {ac[top]:.2f}', f'agent3 - best ({k})': fmt(d[top]),
                      f'CI>0 vs ({k})': f'{sum(v[1] > 0 for v in d.values())}/{len(d)}'})
            if sl is ALL: r['splits won vs best'] = f'{int((a[1] > bl[top][1]).sum())}/15'
        summ.append(r)
    rows = []
    for av in AV:      # like for like with the paper: its code, its embedding setting, its splits
        g, a = pl.G('gte_prompt', av), pl.G('gte_prompt', 'agent3')
        if g is None or a is None: continue
        rows.append({'router': f'{av} (their code, K={av[8:]})', 'gte_prompt, 5 seeds': float(g[1][P5].mean()), 'per seed': ' '.join(f'{x:.2f}' for x in g[1][P5]),
                     'agent3 - row (5 seeds)': fmt(pl.diff(a, g, P5)), 'gte_prompt, 15 splits': float(g[1].mean()), 'agent3 - row (15 splits)': fmt(pl.diff(a, g, ALL)),
                     'splits won': f'{int((a[1] > g[1]).sum())}/15'})
    if rows:
        L += [f'## {pl.name} pool: LLMRouterBench\'s own Avengers router in the paper\'s setting', '```', pd.DataFrame(rows).round(2).to_string(index=False), '```',
              f"The paper reports {'71.94 for Avengers' if pl.name == 'small' else '68.58 for Avengers-Pro (a=1)'} on the same 5 seeds. agent3 on them: {pl.acc('gte_prompt', 'agent3', P5):.2f}.", '']
    rows = []
    for rt in ('agent3', 'cluster64', 'dsroute10', 'knn80'):
        r = {'router': rt}
        for t in TAGS:
            if t != 'q3_query' and pl.G(t, rt) and pl.G('q3_query', rt): r[f'{t} - q3_query'] = fmt(pl.diff(pl.G(t, rt), pl.G('q3_query', rt), ALL))
        rows.append(r)
    L += [f'## {pl.name} pool: what changing the embedding does to a router (same router, 15 splits, paired)', '```', pd.DataFrame(rows).to_string(index=False), '```', '']
    if pl.missing: L += [f'Missing runs ({len(pl.missing)}): ' + ', '.join(sorted(set(pl.missing))[:40]), '']
L[4:4] = ['## Summary: agent3 against the best of our simple baselines under each embedding', '```', pd.DataFrame(summ).round(2).to_string(index=False), '```',
          f'best baseline = highest AvgAcc among our {len(ROUTERS) - 1} simple baselines under that embedding, chosen after the fact; CI>0 vs = baselines agent3 is above with the interval excluding 0.', '']
os.makedirs(os.path.dirname(OUT), exist_ok=True); open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
