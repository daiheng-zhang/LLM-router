"""Embed the prompts of the pools with a BERT-style sentence encoder -> hidden/pools/<pool>_emb_<TAG>.npy (L2-normalised).
The settings are the model's own sentence-transformers configuration: max_seq_length from sentence_bert_config.json and CLS
or mean pooling from 1_Pooling/config.json; no instruction prefix. embed.py covers the decoder-based models.
usage: python embed_enc.py MODEL_DIR TAG [FIELD=prompt]        EMB_POOLS=small,flagship,routerbench (default)
Select the result at scoring time with AR_EMB=<TAG> (lrb_pipeline.py, node_lrb.sh)."""
import os, sys, json, time, numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MP, TAG = sys.argv[1], sys.argv[2]; FIELD = sys.argv[3] if len(sys.argv) > 3 else 'prompt'
MAXT = json.load(open(f'{MP}/sentence_bert_config.json'))['max_seq_length']; pc = json.load(open(f'{MP}/1_Pooling/config.json'))
POOLING = 'cls' if pc.get('pooling_mode_cls_token') else 'mean'; assert POOLING == 'cls' or pc.get('pooling_mode_mean_tokens'), pc
tok = AutoTokenizer.from_pretrained(MP); model = AutoModel.from_pretrained(MP, torch_dtype=torch.float16).cuda().eval()
print('model', MP, 'dim', model.config.hidden_size, 'pooling', POOLING, 'max tokens', MAXT, 'field', FIELD, flush=True)


@torch.no_grad()
def embed(texts, bs=256):
    lens = np.array([len(t) for t in texts]); order = np.argsort(-lens, kind='stable'); out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=MAXT, return_tensors='pt').to('cuda')
        h = model(**b).last_hidden_state.float(); m = b['attention_mask'][:, :, None].float()
        e = h[:, 0] if POOLING == 'cls' else (h * m).sum(1) / m.sum(1)
        out[idx] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    return out


E = embed(['How do I reverse a list in Python?', 'What is the way to invert the order of a Python list?', 'The capital of France is Paris.'])
print(f'check: paraphrase cosine {E[0] @ E[1]:.3f}, unrelated cosine {E[0] @ E[2]:.3f}', flush=True); assert E[0] @ E[1] > E[0] @ E[2] + 0.2
for pool in os.environ.get('EMB_POOLS', 'small,flagship,routerbench').split(','):
    meta = pd.read_parquet(f'{AR}/hidden/pools/{pool}_meta.parquet'); t0 = time.time(); texts = meta[FIELD].tolist()
    n_tok = np.array([len(x) for x in tok(texts[::25], truncation=False)['input_ids']])
    out = embed(texts); assert np.isfinite(out).all() and abs(np.linalg.norm(out, axis=1) - 1).max() < 1e-3
    np.save(f'{AR}/hidden/pools/{pool}_emb_{TAG}.npy', out.astype(np.float16))
    print(pool, out.shape, f'{time.time() - t0:.0f}s', f'share of prompts longer than {MAXT} tokens (1 in 25 sampled): {(n_tok > MAXT).mean():.3f}', flush=True)
print('EMBED_DONE', TAG, flush=True)
