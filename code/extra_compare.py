"""Aggregate results of the generalisation experiments: RouterBench as a third pool, and three more embedding models on all
three pools (node_extra.sh; extra_jobs.py lists the runs).
usage: python code/extra_compare.py [OUT_PREFIX]      default results/extra/compare -> .md and .json (login node; numpy, pandas, pyarrow)
reads  hidden/evals/lrb_gen/<embedding tag>           the new runs
       hidden/evals/{lrb,lrb_abl}/gte_prompt          small and flagship under the 7B embedding (the main experiments)
Run names: a2knn = KNN member of RNCA+ (160 neighbours, cosine, scores thresholded at 0.5), a2mlp = its MLP ensemble,
a2nca = RNCA (KNN in the learned metric), a2ncabce / a2ncainit = the metric trained with BCE / left at its initialisation,
a2full = RNCA+ (code/ablation_a2.py). knnK, logreg (C=0.3), logreg1, logreg3, dsroute1, cluster64 = code/baselines;
avengers64 = LLMRouterBench's Avengers. Nothing was tuned for these runs: RNCA+ keeps the settings fixed on the small pool,
the baselines keep the grids of the main experiments. Statistics: lrb_stats.py (AvgAcc as LLMRouterBench computes it, paired
bootstrap with 1000 draws). The output holds aggregates only."""
import os, sys, json, copy, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('LRB_AR', ROOT)
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/results/extra/compare'
from lrb_stats import AR, Pool

POOLS = ['small', 'flagship', 'routerbench']
TAGS = {'minilm_prompt': ('all-MiniLM-L6-v2', '22M', 384), 'bgel_prompt': ('bge-large-en-v1.5', '335M', 1024),
        'gte15_prompt': ('gte-Qwen2-1.5B-instruct', '1.5B', 1536), 'gte_prompt': ('gte-Qwen2-7B-instruct', '7B', 3584)}
KNN, NCA, FULL, BS = 'a2knn', 'a2nca', 'a2full', 'best_single'
KNNS = [f'knn{k}' for k in (10, 20, 40, 80, 160)]; LRS = ['logreg', 'logreg1', 'logreg3']
PARTS = ['a2mlp', 'a2ncainit', 'a2ncabce', NCA, FULL]; GRID = KNNS + LRS + ['dsroute1', 'cluster64', 'avengers64', BS]
RB_ROWS = ['avengers30', 'avengers64', 'cluster30', 'cluster64', 'dsroute1', 'dsroute10'] + LRS + KNNS + [KNN] + PARTS
DIFFS = [(NCA, KNN), (FULL, KNN), ('a2mlp', KNN), ('a2ncainit', KNN), ('a2ncabce', KNN), (NCA, 'a2ncabce'), (NCA, 'a2ncainit'), (FULL, NCA),
         (NCA, 'best_knn'), (FULL, 'best_knn'), (NCA, 'best_logreg'), (FULL, 'best_logreg'), (NCA, BS), (FULL, BS), (FULL, 'dsroute1'), (FULL, 'cluster64'),
         (NCA, 'knn160'), (FULL, 'knn160'), (FULL, 'logreg'), (FULL, 'logreg1'), (FULL, 'avengers64')]
BASE = {p: Pool(p) for p in POOLS}; NUM = dict(embeddings=TAGS, cells={})


def cell(pool, tag):
    pl = copy.copy(BASE[pool]); pl.tag = tag; pl.cache = {}; return pl


def stats(pl):
    """15-split accuracy of every run of one pool under one embedding, and the paired differences listed in DIFFS"""
    has = lambda n: n is not None and pl.G(n) is not None
    runs = {n: dict(all15=pl.acc(n), paper5=pl.acc(n, 'paper5'), fresh10=pl.acc(n, 'fresh10'), seeds=pl.nseeds(n), sd=pl.sd(n)) for n in [KNN] + PARTS + GRID if has(n)}
    pick = {'best_knn': max((n for n in KNNS if has(n)), key=pl.acc, default=None), 'best_logreg': max((n for n in LRS if has(n)), key=pl.acc, default=None)}
    d = lambda a, b, v='all15': pl.diff(a, pick.get(b, b), v) if has(a) and has(pick.get(b, b)) else None      # best_* = best setting on the test splits
    return dict(runs=runs, **pick, diffs={f'{a}-{b}': d(a, b) for a, b in DIFFS}, fresh10={f'{a}-{KNN}': d(a, KNN, 'fresh10') for a in (NCA, FULL)})


for pool in POOLS:
    for tag in TAGS:
        pl = cell(pool, tag)
        if pl.G(KNN) is None or pl.G(NCA) is None: print('missing cell', pool, tag, flush=True); continue
        NUM['cells'][f'{pool}.{tag}'] = stats(pl); print('cell', pool, tag, flush=True)

# RouterBench under the 7B embedding: every run, in the layout of the main tables (all numbers over the 15 splits)
R = cell('routerbench', 'gte_prompt'); ref = R.refs('all15'); rows = {}
sizes = pd.read_parquet(f'{AR}/hidden/pools/routerbench_meta.parquet', columns=['dataset']).dataset.value_counts()      # the pool; R.ds holds the queries tested in some split
NUM['routerbench'] = dict(queries=int(sizes.sum()), tested=int(len(R.ds)), models=R.models, benchmarks={n: int(sizes[n]) for n in R.dnames},
                          test_per_split=int(np.mean([len(x) for x in R.rows])), best_single=ref['best_name'], rows=rows,
                          refs={k: dict(R.ratios(ref[k], 'all15')) for k in ('random', 'best', 'dsoracle', 'oracle')})
if R.G(FULL) is not None:
    for n in RB_ROWS:
        if R.G(n) is None: print('missing routerbench', n, flush=True); continue
        rows[n] = dict(R.ratios(R.accd(n), 'all15'), seeds=R.nseeds(n), sd=R.sd(n), paper5=R.acc(n, 'paper5'), fresh10=R.acc(n, 'fresh10'),
                       full_minus=R.diff(FULL, n) if n != FULL else None, minus_best_single=R.diff(n, BS))
    dk = R.diffd(NCA, KNN); db = R.diffd(FULL, BS); t = lambda v, i: [float(x[i]) for x in v]
    NUM['routerbench']['per_benchmark'] = {n: dict(best=float(ref['best'][i]), dsoracle=float(ref['dsoracle'][i]), oracle=float(ref['oracle'][i]),
        **{k: float(R.accd(r)[i]) for k, r in (('knn160', 'knn160'), ('logreg', 'logreg'), ('knn', KNN), ('nca', NCA), ('full', FULL))},
        nca_minus_knn=t(dk, i), full_minus_best_single=t(db, i)) for i, n in enumerate(R.dnames)}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(NUM, open(OUT + '.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

# ------------------------------------------------------------------------------------------------------------- markdown
fa = lambda x: '--' if x is None or x != x else f'{x:.2f}'
fd = lambda t: '--' if t is None else f'{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]' + ('*' if t[1] > 0 or t[2] < 0 else '')
def table(head, body): return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(r) + ' |' for r in body] + ['']
rb = NUM['routerbench']
L = ['# Generalisation: RouterBench and three more embedding models', '',
     'Generated by `code/extra_compare.py`. AvgAcc = mean over benchmarks of top-1 accuracy, in percent, averaged over 15 train/test splits',
     '(70/30, the seeds of the main experiments) and, for seeded routers, three router seeds. Differences are paired, with a 95% bootstrap',
     'interval; `*` marks intervals that exclude 0. RNCA+ ran with the settings fixed on the small pool and the 7B embedding.', '',
     '## RouterBench, gte-Qwen2-7B embedding', '',
     f'{rb["queries"]} queries, {len(rb["models"])} models, {len(rb["benchmarks"])} benchmarks (' + ', '.join(f'{k} {v}' for k, v in rb['benchmarks'].items())
     + f'); {rb["test_per_split"]} test queries per split, {rb["tested"]} queries tested in at least one split. Best single model: {rb["best_single"]}.', '']
body = [[lab, '--', fa(rb['refs'][k]['AvgAcc']), fa(rb['refs'][k]['GainR']), fa(rb['refs'][k]['GainB']), fa(rb['refs'][k]['GapO']), '--', '--']
        for lab, k in (('Random Router (expected)', 'random'), ('best single model', 'best'), ('Dataset Oracle', 'dsoracle'), ('Oracle', 'oracle'))]
body += [[n, str(r['seeds']), fa(r['AvgAcc']), fa(r['GainR']), fa(r['GainB']), fa(r['GapO']), fd(r['full_minus']), fd(r['minus_best_single'])] for n, r in rows.items()]
L += table(['run', 'router seeds', 'AvgAcc', 'Gain@R', 'Gain@B', 'Gap@O', 'RNCA+ - row', 'row - best single'], body)
if 'per_benchmark' in rb:
    L += ['Per benchmark (accuracy over 15 splits):', '']
    L += table(['benchmark', 'queries', 'best single', 'Dataset Oracle', 'Oracle', 'knn160', 'logreg', 'a2knn', 'RNCA', 'RNCA+', 'RNCA - a2knn', 'RNCA+ - best single'],
               [[n, str(rb['benchmarks'][n])] + [fa(p[k]) for k in ('best', 'dsoracle', 'oracle', 'knn160', 'logreg', 'knn', 'nca', 'full')]
                + [fd(p['nca_minus_knn']), fd(p['full_minus_best_single'])] for n, p in rb['per_benchmark'].items()])
L += ['## Every pool under every embedding (15 splits)', '',
      'best KNN and best LR are the best of k in {10, 20, 40, 80, 160} and C in {0.3, 1, 3}, chosen on the test splits.', '']
body, dbody, gbody = [], [], []
for key, g in NUM['cells'].items():
    pool, tag = key.split('.'); r = g['runs']; a = lambda n: fa(r[n]['all15']) if n in r else '--'; d = g['diffs']; lab = [pool, TAGS[tag][0]]
    body.append(lab + [f'{a(g["best_knn"])} ({g["best_knn"]})', f'{a(g["best_logreg"])} ({g["best_logreg"]})'] + [a(n) for n in [BS, 'dsroute1', 'cluster64', 'avengers64', KNN] + PARTS])
    dbody.append(lab + [fd(d[k]) for k in (f'{NCA}-{KNN}', f'{FULL}-{KNN}', f'{NCA}-a2ncabce', f'{NCA}-a2ncainit', f'{NCA}-knn160', f'{FULL}-knn160', f'{FULL}-best_logreg', f'{FULL}-{BS}')])
    gbody.append(lab + [a(n) for n in KNNS + LRS])
L += table(['pool', 'embedding', 'best KNN', 'best LR', 'best single', 'dsroute1', 'cluster64', 'avengers64', 'a2knn', 'a2mlp', 'a2ncainit', 'a2ncabce', 'RNCA', 'RNCA+'], body)
L += ['Paired differences:', ''] + table(['pool', 'embedding', 'RNCA - a2knn', 'RNCA+ - a2knn', 'RNCA - BCE metric', 'RNCA - untrained metric', 'RNCA - knn160',
                                          'RNCA+ - knn160', 'RNCA+ - best LR', 'RNCA+ - best single'], dbody)
L += ['Baseline grids:', ''] + table(['pool', 'embedding'] + KNNS + LRS, gbody)
open(OUT + '.md', 'w').write('\n'.join(L)); print('wrote', OUT + '.md', OUT + '.json')
