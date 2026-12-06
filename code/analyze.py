"""Summarise hidden evals: table + paired bootstrap vs a reference router.
usage: python analyze.py OUT_MD REF_NAME name1=prefix1 name2=prefix2 ..."""
import sys, os, json, numpy as np, pandas as pd
AR = (os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); P = f'{AR}/hidden/pools'
out_md, ref = sys.argv[1], sys.argv[2]
items = dict(a.split('=', 1) for a in sys.argv[3:])


def pool(name):
    meta = pd.read_parquet(f'{P}/{name}_meta.parquet'); m = np.load(f'{P}/{name}_mats.npz')
    Y = np.nan_to_num(m['Y'], nan=0.0); te = meta.part.values == 'test30'; tr = ~te
    ds = meta.dataset.values
    names = sorted(set(ds))
    bs = int(np.argmax(np.mean([Y[tr & (ds == d)].mean(0) for d in names], 0)))
    dso = np.array([int(np.argmax(Y[tr & (ds == d)].mean(0))) for d in ds])  # dataset oracle (train-picked)
    return Y[te], ds[te], bs, dso[te]


def stats(S, Y, ds):
    n = len(Y); R = np.argsort(-S, 1, kind='stable'); top1 = R[:, 0]
    got = Y[np.arange(n), top1]; C = Y > 0.5; nc = C.sum(1); rare = (nc >= 1) & (nc <= 3)
    hit = {k: C[np.arange(n)[:, None], R[:, :k]].any(1) for k in (1, 3, 5)}
    return got, rare, hit


def summary(got, rare, hit, ds, idx=None):
    if idx is None: idx = np.arange(len(got))
    g, r, d = got[idx], rare[idx], ds[idx]
    acc = np.mean([g[d == x].mean() for x in np.unique(d)])
    r1 = hit[1][idx][r].mean(); return acc, r1, acc + 0.5 * r1


pools = {'id': pool('small'), 'flagship': pool('flagship')}
pools['lodo'] = pools['id']
key = {'id': 'id_S', 'lodo': 'lodo_S', 'flagship': 'flag_S'}
rows = []; rng = np.random.RandomState(0); B = 1000
cache = {}
for setting in ['id', 'lodo', 'flagship']:
    Y, ds, bs, dso = pools[setting]
    # stratified bootstrap indices
    strata = [np.where(ds == x)[0] for x in np.unique(ds)]
    boots = [np.concatenate([s[rng.randint(0, len(s), len(s))] for s in strata]) for _ in range(B)]
    refs = None
    if ref in items:
        z = np.load(items[ref] + '_scores.npz')
        if key[setting] in z: refs = stats(z[key[setting]], Y, ds)
    # fixed references
    n = len(Y)
    oh = np.zeros_like(Y); oh[:, bs] = 1; base = {'best_single': oh}
    oh2 = np.zeros_like(Y); oh2[np.arange(n), dso] = 1; base['dataset_oracle*'] = oh2
    base['oracle'] = Y + 1e-6 * rng.rand(*Y.shape)
    allS = dict(base)
    for name, pre in items.items():
        z = np.load(pre + '_scores.npz')
        if key[setting] in z: allS[name] = z[key[setting]]
    for name, S in allS.items():
        st = stats(S, Y, ds); acc, r1, J = summary(*st, ds)
        row = dict(setting=setting, router=name, avg_acc=acc, rare_r1=r1, rare_r3=st[2][3][st[1]].mean(),
                   rare_r5=st[2][5][st[1]].mean(), J=J)
        if refs is not None and name not in base and name != ref:
            d = np.array([np.subtract(summary(*st, ds, b), summary(*refs, ds, b)) for b in boots])
            pt = np.subtract(summary(*st, ds), summary(*refs, ds))
            for i, nm in enumerate(['avg_acc', 'rare_r1', 'J']):
                lo, hi = np.percentile(d[:, i], [2.5, 97.5])
                row[f'd{nm}_vs_ref'] = f'{100*pt[i]:+.2f} [{100*lo:+.2f},{100*hi:+.2f}]'
        rows.append(row)
df = pd.DataFrame(rows)
with open(out_md, 'w') as f:
    f.write(f'Reference for paired bootstrap (stratified by benchmark, {B} reps): {ref}\n\n')
    for s in ['id', 'lodo', 'flagship']:
        f.write(f'## {s}\n\n' + df[df.setting == s].drop(columns='setting').round(4).to_string(index=False) + '\n\n')
print(open(out_md).read())
