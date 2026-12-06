import os, numpy as np
class Router:
    def __init__(self):
        self.k = int(os.environ.get('KNN_K', 40)); self.temp = float(os.environ.get('KNN_T', 0))
    def fit(self, train, ctx):
        self.E = train.emb.astype(np.float32); self.Y = train.Y.astype(np.float32); self.prior = self.Y.mean(0)
    def score(self, q):
        sims = q.emb @ self.E.T; k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]; s = np.take_along_axis(sims, nn, 1)
        w = np.exp((s - s.max(1, keepdims=True)) / self.temp) if self.temp > 0 else np.ones_like(s)
        return (w[:, :, None] * self.Y[nn]).sum(1) / w.sum(1, keepdims=True) + 1e-4 * self.prior
