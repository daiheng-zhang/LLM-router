"""Ablation / perturbation variants of the r3 agent3 router (results/r3/agent3/submission/router.py, left untouched).
Router(**kw) with no kwargs reproduces the submission. Extra switches:
  post     where the benchmark posterior P(d|x) comes from: 'tfidf_prompt' (submission), 'tfidf_text' (question text
           only, no prompt template), 'emb' (logistic regression on the embedding), 'single' (no benchmark conditioning)
  no_h     drop the difficulty feature h (curves become per-benchmark constants = soft dataset routing)
  l2, l2c, alpha   the _DCR constants the submission leaves at 1.0
All submission kwargs (configs, C, n_clusters, w_cluster, n_km) pass through."""
import os, importlib.util, numpy as np, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location('r3a3_submission', f'{AR}/results/r3/agent3/submission/router.py')
base = importlib.util.module_from_spec(_s); _s.loader.exec_module(base)


class _DCRv(base._DCR):
    no_h = False

    def feats(self, nn, Y, LC):
        h, c, adv = super().feats(nn, Y, LC)
        return (np.zeros_like(h) if self.no_h else h), c, adv


class Router(base.Router):
    def __init__(self, post='tfidf_prompt', no_h=False, l2=1.0, l2c=1.0, alpha=1.0, **kw):
        super().__init__(**kw)
        self.configs = tuple(tuple(int(v) for v in c) for c in self.configs)
        self.post, self.no_h, self.l2, self.l2c, self.alpha = post, no_h, l2, l2c, alpha

    def _feat(self, d):
        if self.post == 'emb': return d.emb
        return self.v.transform(d.prompt if self.post == 'tfidf_prompt' else d.text)

    def fit(self, tr, ctx):
        torch.manual_seed(ctx.get('seed', 0)); torch.set_num_threads(ctx.get('n_threads', 16))
        names, inv = np.unique(np.array(tr.dataset), return_inverse=True); D = len(names)
        if self.post == 'single':
            inv = np.zeros(len(inv), dtype=inv.dtype); D = 1
        else:
            if self.post != 'emb':
                self.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000).fit(
                    tr.prompt if self.post == 'tfidf_prompt' else tr.text)
            self.clf = LogisticRegression(C=self.C, max_iter=500).fit(self._feat(tr), inv)
        self.E = np.ascontiguousarray(tr.emb, dtype=np.float32); self.Y = (np.nan_to_num(tr.Y) > 0.5).astype(np.float32)
        cost = tr.cost if tr.cost is not None else np.zeros_like(tr.Y)
        self.LC = np.log1p(np.maximum(np.nan_to_num(cost), 0)).mean(1).astype(np.float32)
        sims = self.E @ self.E.T; np.fill_diagonal(sims, -9)
        nn = self._nn(sims)
        self.models = []
        for k, k2, uc, ua in self.configs:
            m = _DCRv(min(k, len(self.E) - 1), min(k2, len(self.E) - 1), l2=self.l2, l2c=self.l2c, alpha=self.alpha,
                      use_c=bool(uc), use_adv=bool(ua))
            m.no_h = self.no_h; m.fit(nn, self.Y, self.LC, inv, D); self.models.append(m)
        if self.w_cluster > 0:
            K = min(self.n_clusters, len(self.E)); prior = self.Y.mean(0); self.kms = []
            for r in range(self.n_km):
                km = KMeans(K, n_init=4, random_state=self.n_km * ctx.get('seed', 0) + r).fit(self.E); lab = km.labels_
                self.kms.append((km, np.stack([self.Y[lab == c].mean(0) if (lab == c).any() else prior for c in range(K)])))

    def score(self, q):
        P = np.ones((len(q.text), 1)) if self.post == 'single' else self.clf.predict_proba(self._feat(q))
        nn = self._nn(q.emb.astype(np.float32) @ self.E.T)
        p = np.mean([m.predict(nn, self.Y, self.LC, P) for m in self.models], 0)
        if self.w_cluster > 0:
            pc = np.mean([acc[km.predict(q.emb.astype(km.cluster_centers_.dtype))] for km, acc in self.kms], 0)
            p = (1 - self.w_cluster) * p + self.w_cluster * pc
        return p
