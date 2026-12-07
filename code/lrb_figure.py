"""The four panels of the paper's "Performance metrics on LLMRouterBench" figure (arXiv 2601.07206v1 Fig. 4: AvgAcc, Gain@R,
Gain@B, Gap@O; small pool, the paper's 5 seeds) for routers run inside LLMRouterBench's pipeline (node_lrb.sh).
usage: python lrb_figure.py OUT_PREFIX [LRB_OUT_DIR] [TAG]      -> OUT_PREFIX.md, OUT_PREFIX.json
Same arithmetic as the figure, which the rows of the paper's Table 11 transcribed below reproduce exactly: per-benchmark
accuracy averaged over seeds, then the mean over benchmarks of acc / Random - 1 (Gain@R), acc / Best Single - 1 (Gain@B), 1 - acc / Oracle
(Gap@O), against the paper's own Random (a sampled router), Best Single and Oracle rows. Router rows = mean over router seeds."""
import os, sys, json, glob, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]; EV = sys.argv[2] if len(sys.argv) > 2 else f'{AR}/hidden/evals/lrb'; TAG = sys.argv[3] if len(sys.argv) > 3 else 'gte_prompt'
SEEDS = [42, 999, 2024, 2025, 3407]; POOL = 'small'
PAPER = {'RouterDC+': (61.33, 46.6, -8.8, 33.3), 'EmbedLLM+': (71.24, 66.2, 5.4, 22.8), 'GraphRouter+': (70.29, 63.6, 3.9, 23.7),
         'MODEL-SAT+': (71.88, 64.4, 6.5, 22.1), 'Avengers': (71.94, 64.6, 6.7, 22.0), 'Dataset Oracle': (73.10, 69.3, 8.3, 20.7)}
names = sorted({os.path.basename(f).split('.')[2].split('@')[0] for f in glob.glob(f'{EV}/{TAG}/{POOL}.42.*.picks.parquet')})
Ys, Ds = [], []
for sd in SEEDS:
    rec = [json.loads(l) for l in open(f'{EV}/data/{POOL}/seed{sd}_split0.7/test.jsonl')]; models = sorted(rec[0]['records'])
    Ys.append(np.array([[r['records'][m] for m in models] for r in rec], float)); Ds.append(np.array([r['dataset'] for r in rec]))
ORD = ['aime', 'math500', 'mathbench', 'mbpp', 'humaneval', 'livecodebench', 'korbench', 'kandk', 'bbh', 'mmlupro', 'gpqa', 'finqa', 'medqa', 'emorynlp', 'meld']
R = np.array([15.56, 70.67, 68.44, 54.06, 58.40, 34.51, 36.94, 35.55, 61.42, 51.47, 43.33, 58.13, 59.95, 35.85, 47.51])     # paper Table 11: Random
B = np.array([73.33, 93.47, 92.89, 53.92, 58.40, 67.57, 54.28, 75.36, 83.83, 67.73, 54.00, 74.51, 77.80, 39.58, 53.51])     # Best Single
O = np.array([87.78, 98.67, 100.0, 93.65, 96.80, 79.68, 77.43, 99.91, 99.32, 93.93, 97.00, 88.21, 98.06, 76.48, 87.62])     # Oracle
assert sorted(set(Ds[0])) == sorted(ORD); per = lambda v, d: 100 * np.array([v[d == n].mean(0) for n in ORD])        # [D] or [D, M], percent
single = np.mean([per(Y, d) for Y, d in zip(Ys, Ds)], 0); orc = np.mean([per(Y.max(1), d) for Y, d in zip(Ys, Ds)], 0); bs = single.mean(0).argmax()
def metrics(a): return {'AvgAcc': a.mean(), 'Gain@R': 100 * (a / R - 1).mean(), 'Gain@B': 100 * (a / B - 1).mean(), 'Gap@O': 100 * (1 - a / O).mean()}
rows = [dict(router=k, source='paper figure', **dict(zip(('AvgAcc', 'Gain@R', 'Gain@B', 'Gap@O'), v)), seeds='') for k, v in PAPER.items()]
ref = {'Random (expected)': single.mean(1), f'Best single ({models[bs]})': single[:, bs], 'Dataset Oracle': single.max(1), 'Oracle': orc}
rows += [dict(router=k, source='recomputed from their test files', **metrics(v), seeds='') for k, v in ref.items()]
for n in names:
    accs = []
    for r in range(10):
        fs = [f'{EV}/{TAG}/{POOL}.{sd}.{n}' + (f'@{r}' if r else '') + '.picks.parquet' for sd in SEEDS]
        if not all(os.path.exists(f) for f in fs): break
        accs.append(np.mean([per(pd.read_parquet(f).score.values, d) for f, d in zip(fs, Ds)], 0))
    if accs: rows.append(dict(router=n, source='their code' if n.startswith('avengers') else 'run in their pipeline', **metrics(np.mean(accs, 0)), seeds=len(accs)))
T = pd.DataFrame(rows); pd.set_option('display.width', 250)
L = ['# Small pool, the paper\'s 5 seeds: the four metrics of the paper\'s "Performance metrics on LLMRouterBench" figure', '',
     f'Embedding setting {TAG}. "+" = the paper reports the peak score on the test set for these trained routers.', '', '```', T.round(2).to_string(index=False), '```', '']
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); open(OUT + '.md', 'w').write('\n'.join(L)); T.to_json(OUT + '.json', orient='records'); print('\n'.join(L))
