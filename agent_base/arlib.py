"""Shared routing-environment library (data container, metrics, CV). Do not edit: the official
scorer uses its own copy of this file."""
from dataclasses import dataclass, field
from typing import List, Optional
import json, os, time
import numpy as np

CORRECT = 0.5   # a model "answers correctly" when its score is > 0.5


@dataclass
class RouteData:
    model_names: List[str]           # M candidate models (pool can differ between environments)
    emb: np.ndarray                  # [n, d] float32, L2-normalised embedding of the full prompt (gte-Qwen2-7B-instruct, 3584-d)
    text: List[str]                  # raw question text (origin_query)
    prompt: List[str]                # full prompt sent to the models (template + question)
    dataset: Optional[List[str]] = None   # benchmark name; ONLY given for training data, None at routing time
    Y: Optional[np.ndarray] = None   # [n, M] score of each model (1 correct / 0 wrong, rarely 0.5); None at routing time
    cost: Optional[np.ndarray] = None  # [n, M] completion tokens of each model (cost proxy); None at routing time
    qid: Optional[List[str]] = None

    def __len__(self):
        return len(self.text)

    def subset(self, idx, keep_labels=True):
        idx = np.asarray(idx)
        g = lambda a: None if a is None else a[idx]
        gl = lambda a: None if a is None else [a[i] for i in idx]
        return RouteData(self.model_names, self.emb[idx], gl(self.text), gl(self.prompt),
                         gl(self.dataset) if keep_labels else None,
                         g(self.Y) if keep_labels else None, g(self.cost) if keep_labels else None, gl(self.qid))

    def queries_only(self):
        """What a router sees at routing time: no dataset name, no scores, no costs."""
        return self.subset(np.arange(len(self)), keep_labels=False)


def load_split(data_dir, name):
    """name in {'fit', 'val'} (agent workspace)."""
    import pandas as pd
    meta = pd.read_parquet(os.path.join(data_dir, f'{name}_meta.parquet'))
    m = np.load(os.path.join(data_dir, f'{name}_mats.npz'))
    emb = np.load(os.path.join(data_dir, f'{name}_emb.npy')).astype(np.float32)
    return RouteData([str(x) for x in m['models']], emb, meta.origin_query.tolist(), meta.prompt.tolist(),
                     meta.dataset.tolist(), m['Y'].astype(np.float32), m['cost'].astype(np.float32),
                     meta.qid.tolist())


def concat(a: RouteData, b: RouteData) -> RouteData:
    c = lambda x, y: None if x is None else np.concatenate([x, y])
    l = lambda x, y: None if x is None else list(x) + list(y)
    return RouteData(a.model_names, c(a.emb, b.emb), l(a.text, b.text), l(a.prompt, b.prompt), l(a.dataset, b.dataset),
                     c(a.Y, b.Y), c(a.cost, b.cost), l(a.qid, b.qid))


def rank_from_scores(S):
    """Descending ranking; ties broken by model index."""
    return np.argsort(-S, axis=1, kind='stable')


def metrics(S, data: RouteData, best_single_idx=None):
    """S: [n, M] router scores (higher = route first). data must carry Y, dataset, cost."""
    Y = data.Y; n, M = Y.shape
    C = Y > CORRECT
    R = rank_from_scores(S)
    top1 = R[:, 0]
    got = Y[np.arange(n), top1]
    ds = np.array(data.dataset)
    names = sorted(set(ds))
    per_ds = {d: float(got[ds == d].mean()) for d in names}
    ncor = C.sum(1)
    rare = (ncor >= 1) & (ncor <= 3)
    out = dict(n=int(n), avg_acc=float(np.mean(list(per_ds.values()))), micro_acc=float(got.mean()), n_rare=int(rare.sum()))
    for k in (1, 3, 5):
        hit = C[np.arange(n)[:, None], R[:, :k]].any(1)
        out[f'rare_recall@{k}'] = float(hit[rare].mean()) if rare.any() else float('nan')
    # rare-expert subsets by exact count
    for c in (1, 2, 3):
        s = ncor == c
        out[f'rare{c}_recall@1'] = float(C[np.arange(n), top1][s].mean()) if s.any() else float('nan')
    out['oracle_avg_acc'] = float(np.mean([Y[ds == d].max(1).mean() for d in names]))
    if best_single_idx is not None:
        out['best_single_avg_acc'] = float(np.mean([Y[ds == d, best_single_idx].mean() for d in names]))
        out['gap_closed'] = (out['avg_acc'] - out['best_single_avg_acc']) / max(1e-9, out['oracle_avg_acc'] - out['best_single_avg_acc'])
    if data.cost is not None:
        out['mean_cost'] = float(data.cost[np.arange(n), top1].mean())
    out['J'] = out['avg_acc'] + 0.5 * out['rare_recall@1']
    out['per_dataset'] = per_ds
    out['top1_model_share'] = {data.model_names[j]: round(float((top1 == j).mean()), 4) for j in np.unique(top1)}
    return out


def best_single(train: RouteData):
    ds = np.array(train.dataset)
    acc = np.mean([train.Y[ds == d].mean(0) for d in sorted(set(ds))], axis=0)
    return int(np.argmax(acc))


def folds_by_dataset(data: RouteData, k=5, seed=1):
    """Stratified (by dataset) fixed folds."""
    rng = np.random.RandomState(seed)
    f = np.zeros(len(data), int); ds = np.array(data.dataset)
    for d in sorted(set(ds)):
        idx = np.where(ds == d)[0]; rng.shuffle(idx)
        f[idx] = np.arange(len(idx)) % k
    return f


def run_router(router_cls, train: RouteData, test: RouteData, ctx):
    r = router_cls()
    t0 = time.time(); r.fit(train, dict(ctx)); tf = time.time() - t0
    q = test.queries_only()
    t0 = time.time(); S = np.asarray(r.score(q), dtype=np.float64); ts = time.time() - t0
    assert S.shape == (len(test), len(train.model_names)), f'score() returned {S.shape}'
    assert np.isfinite(S).all(), 'score() returned non-finite values'
    return S, tf, ts
