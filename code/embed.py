"""Embed origin_query of both pools with Qwen3-Embedding-4B (last-token pooling, L2 norm). GPU."""
import os, sys, numpy as np, pandas as pd, torch, time
from transformers import AutoTokenizer, AutoModel
AR = (os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); MP = os.environ.get('EMB_MODEL', f'{AR}/models/Qwen3-Embedding-4B')
tok = AutoTokenizer.from_pretrained(MP, padding_side='left')
model = AutoModel.from_pretrained(MP, torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
for pool in ['small', 'flagship']:
    meta = pd.read_parquet(f'{AR}/hidden/pools/{pool}_meta.parquet')
    texts = meta.origin_query.tolist()
    lens = [len(t) for t in texts]; order = np.argsort(lens)[::-1]
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    t0 = time.time(); bs = 64
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=1024, return_tensors='pt').to('cuda')
        with torch.no_grad():
            h = model(**b, use_cache=False).last_hidden_state[:, -1].float()
        out[idx] = torch.nn.functional.normalize(h, dim=-1).cpu().numpy()
    np.save(f'{AR}/hidden/pools/{pool}_emb.npy', out.astype(np.float16))
    print(pool, out.shape, f'{time.time()-t0:.0f}s', flush=True)
