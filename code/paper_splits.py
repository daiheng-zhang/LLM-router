"""Reproduce the LLMRouterBench paper protocol splits: 70/30, seeds 42/999/2024/2025/3407 (paper App. B.2).
Writes hidden/pools/<pool>_paper_splits.npz: seeds [S], test [S, N] bool mask aligned to <pool>_meta.parquet rows.
Seed 42 must equal the existing part == 'test30' column."""
import sys, os, types
import numpy as np, pandas as pd, yaml
ROOT = (os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LRB = os.environ.get('AR_LRB') or os.path.join(ROOT, 'LLMRouterBench')
sys.path.insert(0, LRB)
_a = types.ModuleType('baselines.adaptors'); _a.__path__ = []
_c = types.ModuleType('baselines.adaptors.common'); _c.validate_train_ratio = lambda r: None
sys.modules['baselines.adaptors'] = _a; sys.modules['baselines.adaptors.common'] = _c
try:
    import loguru  # noqa
except ImportError:                       # login-node env without loguru: silent stand-in
    class _L:
        def __getattr__(self, k): return lambda *a, **k2: None
    _l = types.ModuleType('loguru'); _l.logger = _L(); sys.modules['loguru'] = _l
from baselines.data_loader import BaselineDataLoader

SEEDS = [int(x) for x in os.environ.get('PS_SEEDS', '42,999,2024,2025,3407').split(',')]
TAG = os.environ.get('PS_TAG', 'paper')   # PS_TAG=fresh PS_SEEDS=1,2,... writes <pool>_fresh_splits.npz (extra splits for robustness checks)
P = os.path.join(ROOT, 'hidden/pools')
for pool, cfg_name in [('small', 'baseline_config.yaml'), ('flagship', 'baseline_config_performance_cost.yaml')]:
    cfg = yaml.safe_load(open(os.path.join(LRB, 'config', cfg_name)))['baseline']
    cfg['results_dir'] = os.path.join(ROOT, 'raw/bench-release')
    ld = BaselineDataLoader(config=cfg); recs = ld.load_all_records()
    meta = pd.read_parquet(f'{P}/{pool}_meta.parquet')
    row = {(d, p): i for i, (d, p) in enumerate(zip(meta.dataset, meta.prompt))}
    assert len(row) == len(meta)
    test = np.zeros((len(SEEDS), len(meta)), dtype=bool)
    for s, seed in enumerate(SEEDS):
        tr, te = ld.split_by_dataset_then_prompt(recs, train_ratio=0.7, random_seed=seed)
        seen = np.zeros(len(meta), dtype=np.int8)
        for r in te: test[s, row[(r.dataset_id, r.prompt)]] = True; seen[row[(r.dataset_id, r.prompt)]] |= 2
        for r in tr: seen[row[(r.dataset_id, r.prompt)]] |= 1
        assert set(np.unique(seen)) <= {1, 2}, np.unique(seen, return_counts=True)
        print(pool, seed, 'test', int(test[s].sum()), 'train', int((~test[s]).sum()))
    if TAG == 'paper':
        assert (test[0] == (meta.part.values == 'test30')).all(), 'seed 42 does not reproduce the existing split'
        print(pool, 'seed-42 mask identical to existing test30: OK')
    np.savez_compressed(f'{P}/{pool}_{TAG}_splits.npz', seeds=np.array(SEEDS), test=test)
