"""Build the offline routing environment from LLMRouterBench result files.

Pools:
  small    = performance setting (20 ~8B models, 15 datasets)  -> agent search pool
  flagship = performance-cost setting (13 API models, 10 datasets) -> hidden transfer pool
Split: paper's split_by_dataset_then_prompt(train_ratio=0.7, seed=42) -> train70 / test30.
train70 is split again per dataset (seed 0, 80/20) into fit / val for the agent.
"""
import sys, json, os, random, collections
import numpy as np, pandas as pd
ROOT = (os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LRB = os.environ.get('AR_LRB') or os.path.join(ROOT, 'LLMRouterBench')
sys.path.insert(0, LRB)
import types
_a = types.ModuleType('baselines.adaptors'); _a.__path__ = []
_c = types.ModuleType('baselines.adaptors.common'); _c.validate_train_ratio = lambda r: None
sys.modules['baselines.adaptors'] = _a; sys.modules['baselines.adaptors.common'] = _c
from baselines.data_loader import BaselineDataLoader
import yaml

RES = os.path.join(ROOT, 'raw/bench-release')
OUT = os.path.join(ROOT, 'hidden/pools'); os.makedirs(OUT, exist_ok=True)

def load(cfg_name):
    cfg = yaml.safe_load(open(os.path.join(LRB, 'config', cfg_name)))['baseline']
    cfg['results_dir'] = RES
    ld = BaselineDataLoader(config=cfg)
    recs = ld.load_all_records()
    return ld, recs, cfg['filters']['models']

def tofloat(x):
    try: return float(x)
    except Exception: return 0.0

for pool, cfg_name in [('small', 'baseline_config.yaml'), ('flagship', 'baseline_config_performance_cost.yaml')]:
    ld, recs, models = load(cfg_name)
    tr, te = ld.split_by_dataset_then_prompt(recs, train_ratio=0.7, random_seed=42)
    models = sorted(set(r.model_name for r in recs))
    mi = {m: i for i, m in enumerate(models)}
    rows = []
    for part, rr in [('train70', tr), ('test30', te)]:
        byq = collections.OrderedDict()
        for r in rr:
            key = (r.dataset_id, r.prompt)
            byq.setdefault(key, []).append(r)
        for (ds, prompt), lst in byq.items():
            M = len(models)
            y = np.full(M, np.nan); cost = np.full(M, np.nan); pt = np.full(M, np.nan); ct = np.full(M, np.nan)
            for r in lst:
                j = mi[r.model_name]
                y[j] = tofloat(r.score); cost[j] = tofloat(r.cost)
                pt[j] = tofloat(r.prompt_tokens); ct[j] = tofloat(r.completion_tokens)
            rows.append(dict(part=part, dataset=ds, prompt=prompt, origin_query=lst[0].origin_query,
                             split=lst[0].split, index=str(lst[0].record_index), n_rec=len(lst),
                             y=y, cost=cost, pt=pt, ct=ct))
    df = pd.DataFrame(rows)
    Y = np.stack(df.y.values)
    print(f'[{pool}] models={len(models)} queries={len(df)} train70={sum(df.part=="train70")} test30={sum(df.part=="test30")}')
    print(f'[{pool}] missing cells={np.isnan(Y).sum()}  n_rec hist={collections.Counter(df.n_rec).most_common(5)}')
    vals = collections.Counter(np.round(Y[~np.isnan(Y)], 3)).most_common(8)
    print(f'[{pool}] score values: {vals}')
    print(df.groupby(['dataset', 'part']).size().unstack())
    # per-dataset fit/val split of train70
    rng = random.Random(0)
    sub = np.array(['test30'] * len(df), dtype=object)
    for ds, g in df[df.part == 'train70'].groupby('dataset'):
        idx = list(g.index); rng.shuffle(idx)
        nv = int(round(0.2 * len(idx)))
        sub[idx[:nv]] = 'val'; sub[idx[nv:]] = 'fit'
    df['sub'] = sub
    df['qid'] = [f'{pool}-{i:05d}' for i in range(len(df))]
    meta = df[['qid', 'part', 'sub', 'dataset', 'split', 'index', 'prompt', 'origin_query']]
    meta.to_parquet(os.path.join(OUT, f'{pool}_meta.parquet'))
    np.savez_compressed(os.path.join(OUT, f'{pool}_mats.npz'), Y=Y, cost=np.stack(df.cost.values),
                        pt=np.stack(df.pt.values), ct=np.stack(df.ct.values), models=np.array(models))
    print(f'[{pool}] sub counts', collections.Counter(sub))
