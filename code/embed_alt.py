"""Embed one text field of both pools with another embedding model -> hidden/pools/<pool>_emb_<TAG>.npy (L2-normalised).
usage: python embed_alt.py MODEL_DIR TAG FIELD [MAX_TOKENS=25000]        FIELD = prompt | origin_query
Select it at scoring time with AR_EMB=<TAG> (lrb_pipeline.py, node_lrb.sh). The LLMRouterBench paper embeds the raw full prompt with
gte-Qwen2-7B-instruct through an API (no instruction, truncated at 25,000 tokens); `MODEL_DIR=models/gte-Qwen2-7B-instruct
TAG=gte_prompt FIELD=prompt` reproduces that locally. A model whose config says is_causal=false (gte-Qwen2) gets
bidirectional attention through an explicit 4-D mask and an appended EOS; other models are run as in embed.py.
Last-token pooling in both cases."""
import os, sys, time, numpy as np, pandas as pd, torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MP, TAG, FIELD = sys.argv[1], sys.argv[2], sys.argv[3]; MAXT = int(sys.argv[4]) if len(sys.argv) > 4 else 25000
BUDGET = int(os.environ.get('EMB_TOKEN_BUDGET', 48000)); DT = torch.bfloat16
cfg = AutoConfig.from_pretrained(MP); BIDIR = getattr(cfg, 'is_causal', True) is False
if BIDIR:
    from transformers import Qwen2Model, Qwen2TokenizerFast          # built-in classes; the repo's remote code is not used
    tok = Qwen2TokenizerFast.from_pretrained(MP); model = Qwen2Model.from_pretrained(MP, torch_dtype=DT, attn_implementation='sdpa')
    EOS = tok.convert_tokens_to_ids('<|endoftext|>')
    enc = lambda t: tok(t, add_special_tokens=False)['input_ids'][:MAXT - 1] + [EOS]
else:
    tok = AutoTokenizer.from_pretrained(MP); model = AutoModel.from_pretrained(MP, torch_dtype=DT, attn_implementation='sdpa')
    enc = lambda t: tok(t, truncation=True, max_length=MAXT)['input_ids']
model = model.cuda().eval(); PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
print('model', MP, 'bidirectional' if BIDIR else 'causal', 'dim', cfg.hidden_size, 'field', FIELD, 'max tokens', MAXT, flush=True)


@torch.no_grad()
def embed(texts, hidden=False):
    ids = [enc(t) or [PAD] for t in texts]; order = np.argsort([-len(x) for x in ids], kind='stable')
    out = np.zeros((len(ids), cfg.hidden_size), np.float32); i = 0; states = {}
    while i < len(order):
        T = len(ids[order[i]]); idx = order[i:i + max(1, min(64, BUDGET // T))]; i += len(idx)
        x = torch.full((len(idx), T), PAD, dtype=torch.long); m = torch.zeros((len(idx), T), dtype=torch.bool)
        for r, j in enumerate(idx):
            x[r, :len(ids[j])] = torch.tensor(ids[j]); m[r, :len(ids[j])] = True
        x, m = x.cuda(), m.cuda()
        am = torch.zeros((len(idx), 1, T, T), dtype=DT, device='cuda').masked_fill(~m[:, None, None, :], torch.finfo(DT).min) if BIDIR else m.long()
        h = model(input_ids=x, attention_mask=am, use_cache=False).last_hidden_state
        e = h[torch.arange(len(idx), device='cuda'), m.sum(1) - 1].float()
        out[idx] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
        if hidden:
            for r, j in enumerate(idx): states[int(j)] = h[r, 0].float().cpu()
    return (out, states) if hidden else out


# ---- checks before the long run
_, st = embed(['the cat sat on the mat', 'the stock market fell sharply today'], hidden=True)
d0 = float((st[0] - st[1]).abs().max())      # same first token, different continuation
print(f'first-position state differs between the two texts by {d0:.4f} (0 = causal attention)', flush=True)
assert (d0 > 1e-3) == BIDIR, 'attention direction is not what the model config asks for'
task = 'Given a web search query, retrieve relevant passages that answer the query'
q = [f'Instruct: {task}\nQuery: how much protein should a female eat', f'Instruct: {task}\nQuery: summit define']
dd = ["As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day. But, as you can see from this chart, you'll need to increase that if you're expecting or training for a marathon. Check out the chart below to see how much protein you should be eating each day.",
      "Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a mountain. : 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or more governments."]
E = embed(q + dd); print('model-card example, query x document scores:', np.round(100 * E[:2] @ E[2:].T, 2).tolist(), flush=True)
if os.environ.get('EMB_CHECK_AGAINST'):      # compare with an existing embedding file on a sample (same field / length settings)
    meta = pd.read_parquet(f'{AR}/hidden/pools/small_meta.parquet'); ref = np.load(os.environ['EMB_CHECK_AGAINST']).astype(np.float32)
    k = np.random.RandomState(0).choice(len(meta), 200, replace=False); c = (embed(meta[FIELD].iloc[k].tolist()) * ref[k]).sum(1)
    print(f'cosine with {os.environ["EMB_CHECK_AGAINST"]} on 200 rows: min {c.min():.4f} mean {c.mean():.4f}', flush=True); sys.exit(0)

for pool in os.environ.get('EMB_POOLS', 'small,flagship').split(','):
    meta = pd.read_parquet(f'{AR}/hidden/pools/{pool}_meta.parquet'); t0 = time.time()
    out = embed(meta[FIELD].tolist())
    assert np.isfinite(out).all() and abs(np.linalg.norm(out, axis=1) - 1).max() < 1e-3
    np.save(f'{AR}/hidden/pools/{pool}_emb_{TAG}.npy', out.astype(np.float16)); print(pool, out.shape, f'{time.time() - t0:.0f}s', flush=True)
print('EMBED_DONE', TAG, flush=True)
