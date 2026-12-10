"""Performance-cost setting (flagship pool; LRB_COST_POOL selects another one), step 2: LLMRouterBench's own Avengers-Pro (baselines/AvengersPro/
balance_cluster_router.py, code unchanged) over its performance weight alpha = 0, 0.01, ..., 1 (cost_sensitivity = 1 - alpha).
usage: python lrb_cost_avpro.py OUT_DIR K TOPK SEED [SEED ...]     -> OUT_DIR/cost/flagship.<seed>.avpro<K>t<TOPK>[@r].picks.npz
Paper setting: K = 64 clusters; top_k is not stated (their balance_config.json says 3, the dataclass default is 1).
Per alpha their build_cluster_model() and route_queries_batch() run as they are; only two things are done for speed: the
k-means fit is memoised (same data, same random_state -> same result for every alpha) and the picks are scored afterwards
in lrb_cost_compare.py. For alpha in CHECK their evaluate_routing() runs too and its accuracy / total cost are stored, so the
offline arithmetic can be checked against their evaluation. LRB_RSEED=r is added to the k-means seed of their config (42)."""
import os, sys, json, io, contextlib, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LRB = os.environ.get('AR_LRB') or f'{AR}/LLMRouterBench'; P = f'{AR}/hidden/pools'; TAG = os.environ.get('AR_EMB', 'gte_prompt'); POOL = os.environ.get('LRB_COST_POOL', 'flagship')
out, K, TOPK, seeds = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; RS = int(os.environ.get('LRB_RSEED', 0))
os.makedirs(f'{out}/cost', exist_ok=True); os.chdir(LRB); sys.path.insert(0, LRB)
import baselines.AvengersPro.balance_cluster_router as bcr
from baselines.AvengersPro.config import SimpleClusterConfig
bcr.BalanceClusterRouter._global_embedding_cache.update(zip(pd.read_parquet(f'{P}/{POOL}_meta.parquet').prompt, np.load(f'{P}/{POOL}_emb_{TAG}.npy').astype(float)))
ALPHAS = np.round(np.arange(101) / 100, 2); CHECK = (0.0, 0.5, 0.8, 1.0)
_KM = bcr.KMeans


class MemoKMeans:
    """sklearn KMeans with fit_predict memoised on (arguments, data)."""
    memo = {}
    def __init__(self, **kw): self.kw = kw
    def fit_predict(self, X):
        key = (tuple(sorted(self.kw.items())), X.shape, float(X.sum()), float((X * X[::-1]).sum()))
        if key not in MemoKMeans.memo:
            km = _KM(**self.kw); MemoKMeans.memo[key] = (km.fit_predict(X), km.cluster_centers_)
        lab, self.cluster_centers_ = MemoKMeans.memo[key]; return lab


bcr.KMeans = MemoKMeans
base = json.load(open('baselines/AvengersPro/config/balance_config.json'))
for seed in seeds:
    res = f'{out}/cost/{POOL}.{seed}.avpro{K}t{TOPK}' + (f'@{RS}' if RS else '') + '.picks.npz'
    if os.path.exists(res): continue
    d = f'{out}/data/{POOL}/seed{seed}_split0.7'; MemoKMeans.memo.clear()
    c = dict(base, train_data_path=f'{d}/train.jsonl', test_data_path=f'{d}/test.jsonl', baseline_scores_path=f'{d}/baseline_scores.json',
             n_clusters=K, top_k=TOPK, seed=base['seed'] + RS, max_workers=4)
    cf = res[:-10] + '.config.json'; json.dump(c, open(cf, 'w'), indent=1); cfg = SimpleClusterConfig.from_file(cf)
    picks, chk = [], {}; sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        r = bcr.BalanceClusterRouter(cfg); train, test = r.load_and_split_data()
    queries = [it['query'] for it in test]
    for a in ALPHAS:
        r.config.performance_weight = float(a); r.config.cost_sensitivity = float(round(1 - a, 2))
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            r.build_cluster_model(train); sel = r.route_queries_batch(queries)
            if float(a) in CHECK:
                e = r.evaluate_routing(test); chk[float(a)] = (e['accuracy'], e['cost_analysis']['total_cost'])
                assert [x['selected_models'] for x in e['routing_details']] == sel
        picks.append([r.available_models.index(s[0]) for s in sel]); sink.seek(0); sink.truncate()
    np.savez_compressed(res[:-4] + '.tmp.npz', picks=np.array(picks, np.int16), alphas=ALPHAS, models=np.array(r.available_models),
                        check_alpha=np.array(sorted(chk)), check=np.array([chk[k] for k in sorted(chk)]))
    os.replace(res[:-4] + '.tmp.npz', res); print('avpro', K, TOPK, seed, RS, {k: (round(v[0], 2), round(v[1], 2)) for k, v in chk.items()}, flush=True)
