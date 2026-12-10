"""A third pool for the generalisation experiment: RouterBench (Hu et al., 2024), zero-shot table, written in the file
formats of the LLMRouterBench pipeline so that lrb_pipeline.py scores routers on it unchanged.
Protocol, fixed before any router was run on this data:
  benchmarks  the seven of the RouterBench paper: MMLU (its 57 subjects merged), HellaSwag, GSM8K, ARC-Challenge, Winogrande,
              MBPP and MT-Bench (its three parts merged, 80 questions). The other small tasks in the file are left out.
  models      all 11; score = the table's performance value (graded for GSM8K and MT-Bench); cost = total_cost
  query       the prompt's message list joined with blank lines; repeated (benchmark, query) pairs keep their first row
  splits      LLMRouterBench's split_by_dataset_then_prompt re-implemented: random.seed(seed) once, then per benchmark (in
              alphabetical order) a shuffle of the prompts in file order, 70% train; the same 15 seeds as the other pools
writes  hidden/pools/routerbench_meta.parquet, hidden/pools/routerbench_mats.npz
        OUT_DIR/data/routerbench/seed<S>_split0.7/{train.jsonl, test.jsonl, baseline_scores.json}
usage: python -I code/build_routerbench.py OUT_DIR        (login node; pandas)        e.g. hidden/evals/lrb"""
import os, sys, ast, json, random, collections, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.abspath(sys.argv[1])
SEEDS = [42, 999, 2024, 2025, 3407] + list(range(1, 11)); POOL = 'routerbench'
BENCH = {'mmlu': 'mmlu', 'hellaswag': 'hellaswag', 'grade-school-math': 'gsm8k', 'arc-challenge': 'arc-challenge',
         'winogrande': 'winogrande', 'mbpp': 'mbpp', 'mtbench': 'mtbench'}                # prefix of eval_name -> benchmark


def bench(e):
    return BENCH.get('mmlu' if e.startswith('mmlu-') else 'mtbench' if e.startswith('mtbench') else e)


def text(p):
    try: v = ast.literal_eval(p)
    except (ValueError, SyntaxError): return p
    return '\n\n'.join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)


df = pd.read_pickle(f'{AR}/raw/routerbench/routerbench_0shot.pkl')
cols = [c for c in df.columns if c + '|total_cost' in df.columns]; models = [c.split('/')[-1] for c in cols]
assert len(set(models)) == len(models) == 11, models
df = df.assign(dataset=df.eval_name.map(bench), query=df.prompt.map(text)); n0 = len(df)
df = df[df.dataset.notna()]; n1 = len(df); df = df.drop_duplicates(['dataset', 'query']).reset_index(drop=True)
df['index'] = df.groupby('dataset').cumcount()
Y = df[cols].to_numpy(np.float32); C = df[[c + '|total_cost' for c in cols]].to_numpy(np.float64)
assert np.isfinite(Y).all() and np.isfinite(C).all() and Y.min() >= 0 and Y.max() <= 1 and (df['query'].str.len() > 0).all()
print(f'rows in file {n0}, in the seven benchmarks {n1}, after dropping repeats {len(df)}; models {models}')
print(df.dataset.value_counts().to_dict())
print('mean score per model', dict(zip(models, Y.mean(0).round(3))), '| oracle', Y.max(1).mean().round(3))

os.makedirs(f'{AR}/hidden/pools', exist_ok=True)
meta = pd.DataFrame(dict(qid=[f'{POOL}-{i:05d}' for i in range(len(df))], dataset=df.dataset, index=df['index'].astype(str),
                         prompt=df['query'], origin_query=df['query'], eval_name=df.eval_name, sample_id=df.sample_id))
meta.to_parquet(f'{AR}/hidden/pools/{POOL}_meta.parquet')
np.savez_compressed(f'{AR}/hidden/pools/{POOL}_mats.npz', Y=Y, cost=C, models=np.array(models))

items = [dict(query=q, dataset=d, index=int(i), records={m: float(y) for m, y in zip(models, Y[r])},
              usages={m: dict(completion_tokens=0, cost=float(c), prompt_tokens=0) for m, c in zip(models, C[r])})
         for r, (q, d, i) in enumerate(zip(df['query'], df.dataset, df['index']))]
by = collections.defaultdict(list)
for it in items: by[it['dataset']].append(it)                                              # file order = index order
for seed in SEEDS:
    random.seed(seed); tr, te = [], []
    for d in sorted(by):
        n = len(by[d]); idx = list(range(n)); random.shuffle(idx); keep = set(idx[:int(n * 0.7)])
        for i, it in enumerate(by[d]): (tr if i in keep else te).append(it)
    out = f'{OUT}/data/{POOL}/seed{seed}_split0.7'; os.makedirs(out, exist_ok=True)
    for name, part in (('train', tr), ('test', te)):
        part.sort(key=lambda x: (x['dataset'], x['index']))
        with open(f'{out}/{name}.jsonl', 'w', encoding='utf-8') as f:
            for it in part: f.write(json.dumps(it, ensure_ascii=False) + '\n')
    base = {m: {d: round(100 * float(np.mean([it['records'][m] for it in te if it['dataset'] == d])), 2) for d in sorted(by)} for m in models}
    json.dump(base, open(f'{out}/baseline_scores.json', 'w'), indent=2)
    best = max(models, key=lambda m: np.mean(list(base[m].values())))
    print(f'seed {seed}: train {len(tr)} test {len(te)}; best single on test {best} {np.mean(list(base[best].values())):.2f}; '
          f'Dataset Oracle {np.mean([max(base[m][d] for m in models) for d in sorted(by)]):.2f}')
print('BUILD_DONE', POOL)
