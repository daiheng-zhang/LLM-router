"""Copy fit/val (small pool only, the paper's embedding) into agent_base/data. Test30 and the flagship pool never leave hidden/."""
import os, numpy as np, pandas as pd
AR = (os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); P = f'{AR}/hidden/pools'; O = f'{AR}/agent_base/data'
meta = pd.read_parquet(f'{P}/small_meta.parquet'); m = np.load(f'{P}/small_mats.npz'); emb = np.load(f'{P}/small_emb_gte_prompt.npy')
for name in ['fit', 'val']:
    k = (meta['sub'] == name).values
    meta[k][['qid', 'dataset', 'origin_query', 'prompt']].reset_index(drop=True).to_parquet(f'{O}/{name}_meta.parquet')
    np.savez_compressed(f'{O}/{name}_mats.npz', Y=m['Y'][k].astype(np.float32), cost=m['ct'][k].astype(np.float32), models=m['models'])
    np.save(f'{O}/{name}_emb.npy', emb[k])
    print(name, k.sum())
