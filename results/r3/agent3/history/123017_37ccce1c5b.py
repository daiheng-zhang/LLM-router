"""Difficulty-conditioned benchmark router (DCR).

1. Benchmark posterior P(d|x): TF-IDF (word 1-2 grams) of the full prompt -> multinomial logistic regression
   (prompt templates make the benchmark almost perfectly identifiable; learned, nothing hard-coded).
2. Query difficulty h(x): logit of the mean correctness, over ALL models, of the k nearest training queries
   (cosine on the embedding). Pooling the 20 models makes this a low-variance 1-d statistic.
3. Per (benchmark d, model j) logistic curve  p_j(x|d) = sigmoid(a_dj + b_dj * h(x)), fit jointly by L-BFGS on
   leave-one-out h of the training queries, with an L2 pull of b_dj towards 1 (a_dj initialised at logit acc_dj).
   Models differ in how fast they degrade with difficulty, so the best model changes along h.
4. score_j(x) = sum_d P(d|x) p_j(x|d).
"""
import numpy as np, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class Router:
    def __init__(self, k=80, l2=1.0, C=10.0):
        self.k, self.l2, self.C = k, l2, C

    def _h(self, sims):
        k = min(self.k, sims.shape[1] - 1)
        nn = np.argpartition(-sims, k - 1, 1)[:, :k]
        h = self.Y[nn].mean((1, 2)); e = 0.5 / k
        return np.log((h + e) / (1 - h + e))

    def fit(self, tr, ctx):
        torch.manual_seed(ctx.get('seed', 0)); torch.set_num_threads(ctx.get('n_threads', 16))
        self.names, inv = np.unique(np.array(tr.dataset), return_inverse=True); D = len(self.names)
        self.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000).fit(tr.prompt)
        self.clf = LogisticRegression(C=self.C, max_iter=500).fit(self.v.transform(tr.prompt), inv)
        self.E = np.ascontiguousarray(tr.emb, dtype=np.float32); self.Y = (tr.Y > 0.5).astype(np.float32)
        M = self.Y.shape[1]
        sims = self.E @ self.E.T; np.fill_diagonal(sims, -9)          # leave-one-out neighbourhoods
        H = torch.tensor(self._h(sims), dtype=torch.float64)
        Yt = torch.tensor(self.Y, dtype=torch.float64); dI = torch.tensor(inv)
        mu = np.stack([self.Y[inv == j].mean(0) for j in range(D)])
        A = torch.logit(torch.tensor(mu, dtype=torch.float64).clamp(0.02, 0.98)).requires_grad_(True)
        B = torch.ones(D, M, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([A, B], max_iter=200, line_search_fn='strong_wolfe')
        def clo():
            opt.zero_grad()
            z = A[dI] + B[dI] * H[:, None]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Yt, reduction='sum') + self.l2 * ((B - 1) ** 2).sum()
            loss.backward(); return loss
        opt.step(clo)
        self.A = A.detach().numpy(); self.B = B.detach().numpy()

    def score(self, q):
        P = self.clf.predict_proba(self.v.transform(q.prompt))            # [n, D]
        h = self._h(q.emb.astype(np.float32) @ self.E.T)                  # [n]
        z = self.A[None] + self.B[None] * h[:, None, None]                # [n, D, M]
        return (P[:, :, None] / (1 + np.exp(-z))).sum(1)
