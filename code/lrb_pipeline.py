"""Run a router inside LLMRouterBench's own pipeline (clone at AR_LRB, code unchanged).
  data   train.jsonl / test.jsonl written by their adaptor (node_lrb.sh): their loader, their 70/30 split
  run    their baselines/AvengersPro/simple_cluster_router.py main(): their data loading, routing loop, scoring, result JSON
Methods: avengers<K> = their SimpleClusterRouter as is, with their shipped small-model config (seed 42, top_k 1, beta 9;
n_clusters K: the config says 30, their CLI default is 32); NAME:router.py = a router with our interface (its environment
variables through LRB_ENV='VAR=value,...'), plugged in by replacing only build_cluster_model and route_queries_batch of
their class.
Their embedding API is not reachable from here: embeddings come from hidden/pools/<pool>_emb_<AR_EMB>.npy through the
class-level cache that their own ablation scripts prefill (AR_EMB default gte_prompt = the paper's setting).
LRB_RSEED=r (default 0, may be given inside LRB_ENV) = router seed: ctx['seed'] of a plugged-in router, added to the k-means
seed of their config for Avengers; runs with r > 0 are saved as <method>@r.
usage: python lrb_pipeline.py POOL METHOD[:router.py] OUT_DIR SEED [SEED ...]     -> OUT_DIR/<AR_EMB>/<pool>.<seed>.<method>.json"""
import os, sys, json, importlib.util, numpy as np, pandas as pd
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LRB = os.environ.get('AR_LRB') or f'{AR}/LLMRouterBench'; P = f'{AR}/hidden/pools'; TAG = os.environ.get('AR_EMB', 'gte_prompt')
pool, method, out, seeds = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3]), sys.argv[4:]; os.makedirs(f'{out}/{TAG}', exist_ok=True)
name, _, path = method.partition(':'); path = os.path.join(AR, path)
os.environ.update(dict(kv.split('=') for kv in os.environ.get('LRB_ENV', '').split(',') if kv))
RS = int(os.environ.get('LRB_RSEED', 0)); os.chdir(LRB); sys.path[:0] = [LRB, f'{AR}/agent_base']
import baselines.AvengersPro.simple_cluster_router as scr
from arlib import RouteData, rank_from_scores
Base = scr.SimpleClusterRouter
Base._global_embedding_cache.update(zip(pd.read_parquet(f'{P}/{pool}_meta.parquet').prompt, np.load(f'{P}/{pool}_emb_{TAG}.npy').astype(float)))


class Keep(Base):
    """Their router; only keeps the per-query details that their evaluation computes."""
    def evaluate_routing(self, test_data):
        r = super().evaluate_routing(test_data); Keep.details = r['routing_details']; return r


class Plug(Keep):
    """Their pipeline with the model building and the per-query choice delegated to one of our routers."""
    def _data(self, queries, items=None):
        E = np.stack([self._global_embedding_cache[q] for q in queries]).astype(np.float32); M = self.available_models
        if items is None: return RouteData(M, E, queries, queries)
        Y = np.array([[it['records'][m] for m in M] for it in items], np.float32)
        C = np.array([[it['usages'][m]['completion_tokens'] or 0 for m in M] for it in items], np.float32)
        return RouteData(M, E, queries, queries, [it['dataset'] for it in items], Y, C)       # their files have no separate question text

    def build_cluster_model(self, train_data):
        self.available_models = sorted({m for it in train_data for m in it['records']} - set(self.config.excluded_models))
        spec = importlib.util.spec_from_file_location('router_mod', path); mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, os.path.dirname(path)); spec.loader.exec_module(mod); self.r = mod.Router()
        import torch
        self.r.fit(self._data([it['query'] for it in train_data], train_data),
                   dict(seed=RS, device='cuda' if torch.cuda.is_available() else 'cpu', n_threads=int(os.environ.get('AR_THREADS', '16'))))

    def route_queries_batch(self, queries):
        top = rank_from_scores(np.asarray(self.r.score(self._data(queries)), np.float64))[:, :self.config.max_router]
        return [[self.available_models[j] for j in row] for row in top]


scr.SimpleClusterRouter = Keep if name.startswith('avengers') else Plug          # the class their main() instantiates
cfg = json.load(open('baselines/AvengersPro/config/simple_config_small_models.json')); cfg.pop('embedding_config_path')   # no MySQL cache
for seed in seeds:
    d = f'{out}/data/{pool}/seed{seed}_split0.7'; res = f'{out}/{TAG}/{pool}.{seed}.{name}' + (f'@{RS}' if RS else '') + '.json'
    if os.path.exists(res): continue
    miss = [1 for f in ('train', 'test') for l in open(f'{d}/{f}.jsonl') if json.loads(l)['query'] not in Base._global_embedding_cache]
    assert not miss, f'{len(miss)} queries without a precomputed embedding'
    c = dict(cfg, train_data_path=f'{d}/train.jsonl', test_data_path=f'{d}/test.jsonl', baseline_scores_path=f'{d}/baseline_scores.json',
             max_workers=4, seed=cfg['seed'] + RS, **({'n_clusters': int(name[8:])} if name.startswith('avengers') else {}))
    json.dump(c, open(res[:-5] + '.config.json', 'w'), indent=1)
    sys.argv = ['simple_cluster_router', '--config', res[:-5] + '.config.json', '--output', res + '.tmp']
    scr.main()                                                                   # exits with status 1 on any error
    pd.DataFrame([dict(dataset=x['dataset'], index=str(x['index']), model=x['selected_models'][0], score=float(x['is_correct']))
                  for x in Keep.details]).to_parquet(res[:-5] + '.picks.parquet')
    os.replace(res + '.tmp', res)
