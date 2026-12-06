"""Starting point: KNN historical-performance router (a strong baseline in the literature).

p_m(x) = sum_{i in N_k(x)} w_i y_im / sum w_i, route to argmax_m p_m(x).
"""
import numpy as np


class Router:
    def __init__(self, k=40, temp=0.0):
        self.k = k; self.temp = temp

    def fit(self, train, ctx):
        self.E = train.emb.astype(np.float32)
        self.Y = train.Y.astype(np.float32)
        # tie-break toward the model with the best overall accuracy
        self.prior = self.Y.mean(0)

    def score(self, q):
        sims = q.emb @ self.E.T                                   # cosine (embeddings are L2-normalised)
        k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(sims, nn, 1)
        w = np.exp(s / self.temp) if self.temp > 0 else np.ones_like(s)
        p = (w[:, :, None] * self.Y[nn]).sum(1) / w.sum(1, keepdims=True)
        return p + 1e-4 * self.prior
