"""Utility-targeted, hierarchically-shrunk KNN router (see NOTES.md).

score_m(x) = A_m(x) + b * R_m(x)
  A_m: dataset-size-weighted local accuracy (k_A neighbours), shrunk toward a soft benchmark prior
  R_m: local rate of "model m is correct AND the query is rare (1-3 models correct)" (k_R neighbours),
       shrunk toward the soft benchmark prior; b = 0.5 * N / N_rare  (= the J-objective exchange rate)
Soft benchmark prior: P(benchmark | x) from k_d nearest neighbours, times per-benchmark mean utilities.
"""
import numpy as np


def _topk(sims, k):
    k = min(k, sims.shape[1])
    nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    return nn


class Router:
    def __init__(self, kA=80, tA=80, kR=160, tR=100, kd=20, b=None):
        self.kA, self.tA, self.kR, self.tR, self.kd, self.b = kA, tA, kR, tR, kd, b

    def fit(self, train, ctx):
        Y = train.Y.astype(np.float32); C = (Y > 0.5).astype(np.float32)
        nc = C.sum(1); rare = ((nc >= 1) & (nc <= 3)).astype(np.float32)
        N = len(Y)
        if train.dataset is not None:
            ds = np.array(train.dataset)
        else:
            ds = np.zeros(N, dtype=object)
        u, inv, cnt = np.unique(ds, return_inverse=True, return_counts=True)
        a = N / (len(u) * cnt[inv])                       # per-benchmark weighting (avg_acc is a macro mean)
        self.b_ = 0.5 * N / max(rare.sum(), 1.0) if self.b is None else self.b
        self.UA = (Y * a[:, None]).astype(np.float32)
        self.UR = (C * (rare * a.mean())[:, None]).astype(np.float32)
        self.D = np.eye(len(u), dtype=np.float32)[inv]
        self.muA = (self.D.T @ self.UA) / cnt[:, None]
        self.muR = (self.D.T @ self.UR) / cnt[:, None]
        self.E = train.emb.astype(np.float32)
        self.prior = Y.mean(0)

    def score(self, q):
        sims = q.emb.astype(np.float32) @ self.E.T
        Pd = self.D[_topk(sims, self.kd)].mean(1)
        pA = Pd @ self.muA; pR = Pd @ self.muR
        nn = _topk(sims, self.kA); A = (self.UA[nn].sum(1) + self.tA * pA) / (nn.shape[1] + self.tA)
        nn = _topk(sims, self.kR); R = (self.UR[nn].sum(1) + self.tR * pR) / (nn.shape[1] + self.tR)
        return A + self.b_ * R + 1e-4 * self.prior
