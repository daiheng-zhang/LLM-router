"""Baseline `prev_agent`: best router of an earlier agent search on a weaker setup (Qwen3-Embedding-4B of the question),
code unchanged. Difficulty-Conditioned Router (DCR), small ensemble.

For a query x:
  P(d|x)   benchmark posterior: TF-IDF(prompt, 1-2 grams) -> multinomial logistic regression (learned from train.dataset).
  h(x)     difficulty = logit of the mean correctness, over ALL M models, of the k nearest training queries (cosine).
  c(x)     effort     = mean log completion-tokens (averaged over models) of the same k neighbours.
  adv_j(x) local relative advantage of model j = smoothed logit of model j's accuracy on the k2 nearest neighbours
           minus the mean of that over models.
  p_j(x|d) = sigmoid(a_dj + b_dj h(x) + g_dj c(x) + s_d adv_j(x)),  b,g = shared per-model slope + per-benchmark
           deviation (L2), fit jointly by L-BFGS on leave-one-out features of the training queries.
  DCR_j(x) = sum_d P(d|x) p_j(x|d), averaged over the nested feature sets {h}, {h,c}, {h,c,adv} (model averaging).
  score_j(x) = 0.5 * DCR_j(x) + 0.5 * mean over 4 k-means partitions (K=32) of acc_j(cell of x)
           (structured expert + non-parametric local expert)
Pool-agnostic: nothing depends on model identities or benchmark names.
"""
import numpy as np, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans


class _DCR:
    def __init__(self, k, k2, l2=1.0, l2c=1.0, alpha=1.0, use_c=True, use_adv=True):
        self.k, self.k2, self.l2, self.l2c, self.alpha, self.use_c, self.use_adv = k, k2, l2, l2c, alpha, use_c, use_adv

    def feats(self, nn, Y, LC):
        """nn: [n, >=max(k,k2)] neighbour indices sorted by decreasing similarity."""
        k, k2 = self.k, self.k2
        Yn = Y[nn[:, :max(k, k2)]]
        h = Yn[:, :k].mean((1, 2)); e = 0.5 / k; h = np.log((h + e) / (1 - h + e))
        pj = (Yn[:, :k2].sum(1) + 0.5 * self.alpha) / (k2 + self.alpha); lj = np.log(pj / (1 - pj))
        adv = lj - lj.mean(1, keepdims=True)
        c = LC[nn[:, :k]].mean(1)
        return h, c, adv

    def fit(self, nn, Y, LC, inv, D):
        M = Y.shape[1]
        h, c, adv = self.feats(nn, Y, LC)
        self.hm, self.hs = h.mean(), h.std() + 1e-9; self.cm, self.cs = c.mean(), c.std() + 1e-9
        h = (h - self.hm) / self.hs; c = (c - self.cm) / self.cs
        mu = np.stack([Y[inv == j].mean(0) for j in range(D)])
        T = lambda a: torch.tensor(a, dtype=torch.float64)
        H, C, AD, Yt, dI = T(h), T(c), T(adv), T(Y), torch.tensor(inv)
        z0 = lambda *s: torch.zeros(*s, dtype=torch.float64, requires_grad=True)
        A = torch.logit(T(mu).clamp(0.02, 0.98)).requires_grad_(True)
        B, Bs, G, Gs, Sd, Ss = z0(D, M), z0(1, M), z0(D, M), z0(1, M), z0(D, 1), z0(1, 1)
        opt = torch.optim.LBFGS([A, B, Bs, G, Gs, Sd, Ss], max_iter=300, line_search_fn='strong_wolfe')
        def clo():
            opt.zero_grad()
            z = A[dI] + (Bs + B)[dI] * H[:, None]
            if self.use_c: z = z + (Gs + G)[dI] * C[:, None]
            if self.use_adv: z = z + (Ss + Sd)[dI] * AD
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Yt, reduction='sum') \
                + self.l2 * ((B ** 2).sum() + (G ** 2).sum()) + self.l2c * (Sd ** 2).sum()
            loss.backward(); return loss
        opt.step(clo)
        with torch.no_grad():
            self.A, self.B = A.numpy(), (Bs + B).numpy()
            self.G = (Gs + G).numpy() if self.use_c else np.zeros_like(self.B)
            self.S = (Ss + Sd).numpy() if self.use_adv else np.zeros((D, 1))

    def predict(self, nn, Y, LC, P):
        h, c, adv = self.feats(nn, Y, LC)
        h = (h - self.hm) / self.hs; c = (c - self.cm) / self.cs
        z = self.A[None] + self.B[None] * h[:, None, None] + self.G[None] * c[:, None, None] + self.S[None] * adv[:, None, :]
        return (P[:, :, None] / (1 + np.exp(-z))).sum(1)


class Router:
    def __init__(self, configs=((80, 20, 0, 0), (80, 20, 1, 0), (80, 20, 1, 1)), C=10.0, use_c=True, use_adv=True,
                 n_clusters=32, w_cluster=0.5, n_km=4):
        self.configs, self.C, self.use_c, self.use_adv = configs, C, use_c, use_adv
        self.n_clusters, self.w_cluster, self.n_km = n_clusters, w_cluster, n_km

    def _nn(self, sims):
        kk = min(max(max(c[0], c[1]) for c in self.configs), sims.shape[1] - 1)
        nn = np.argpartition(-sims, kk - 1, 1)[:, :kk]
        o = np.argsort(-np.take_along_axis(sims, nn, 1), 1, kind='stable')
        return np.take_along_axis(nn, o, 1)

    def fit(self, tr, ctx):
        torch.manual_seed(ctx.get('seed', 0)); torch.set_num_threads(ctx.get('n_threads', 16))
        names, inv = np.unique(np.array(tr.dataset), return_inverse=True); D = len(names)
        self.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000).fit(tr.prompt)
        self.clf = LogisticRegression(C=self.C, max_iter=500).fit(self.v.transform(tr.prompt), inv)
        self.E = np.ascontiguousarray(tr.emb, dtype=np.float32); self.Y = (np.nan_to_num(tr.Y) > 0.5).astype(np.float32)
        cost = tr.cost if tr.cost is not None else np.zeros_like(tr.Y)
        self.LC = np.log1p(np.maximum(np.nan_to_num(cost), 0)).mean(1).astype(np.float32)
        sims = self.E @ self.E.T; np.fill_diagonal(sims, -9)          # leave-one-out neighbourhoods
        nn = self._nn(sims)
        self.models = []
        for k, k2, uc, ua in self.configs:
            m = _DCR(min(k, len(self.E) - 1), min(k2, len(self.E) - 1), use_c=bool(uc), use_adv=bool(ua))
            m.fit(nn, self.Y, self.LC, inv, D); self.models.append(m)
        if self.w_cluster > 0:   # non-parametric local expert: k-means cell accuracy (Avengers-style)
            K = min(self.n_clusters, len(self.E)); prior = self.Y.mean(0); self.kms = []
            for r in range(self.n_km):   # several k-means partitions (seeds), averaged: removes the partition lottery
                km = KMeans(K, n_init=4, random_state=self.n_km * ctx.get('seed', 0) + r).fit(self.E); lab = km.labels_
                self.kms.append((km, np.stack([self.Y[lab == c].mean(0) if (lab == c).any() else prior for c in range(K)])))

    def score(self, q):
        P = self.clf.predict_proba(self.v.transform(q.prompt))
        nn = self._nn(q.emb.astype(np.float32) @ self.E.T)
        p = np.mean([m.predict(nn, self.Y, self.LC, P) for m in self.models], 0)
        if self.w_cluster > 0:
            pc = np.mean([acc[km.predict(q.emb.astype(km.cluster_centers_.dtype))] for km, acc in self.kms], 0)
            p = (1 - self.w_cluster) * p + self.w_cluster * pc
        return p
