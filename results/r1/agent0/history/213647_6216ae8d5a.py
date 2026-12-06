"""Utility-targeted, difficulty-conditioned, hierarchically-shrunk KNN router (see NOTES.md).

local_m(x) = (1-mu) * [A_m(x) + b * R_m(x)] + mu * [A^dh_m(x) + b * R^dh_m(x)]
  A_m: dataset-size-weighted local accuracy (k_A neighbours), shrunk toward a soft benchmark prior
  R_m: local rate of "model m is correct AND the query is rare (1-3 models correct)" (k_R neighbours),
       shrunk toward the soft benchmark prior; b = 0.5 * N / N_rare  (= the J-objective exchange rate)
Soft benchmark prior: P(benchmark | x) from k_d nearest neighbours, times per-benchmark mean utilities.
A^dh/R^dh: same utilities averaged over training queries of the soft-predicted benchmark whose
       (leave-self-out, k_h-NN) predicted difficulty matches the query's (Gaussian kernel, width bw).
Novelty gate: if the query's mean top-k_n similarity is far below what queries of its (predicted) benchmark
usually get, blend toward the global macro-averaged utility (best-single-like) ranking.
"""
import numpy as np


def _topk(sims, k):
    k = min(k, sims.shape[1])
    nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    return nn


class Router:
    def __init__(self, kA=80, tA=80, kR=160, tR=100, kd=20, b=None, kn=20, q=5, off=0.05, tau=0.01, gate=True,
                 mu=0.8, kh=40, bw=0.05):
        self.kA, self.tA, self.kR, self.tR, self.kd, self.b = kA, tA, kR, tR, kd, b
        self.kn, self.q, self.off, self.tau, self.gate = kn, q, off, tau, gate
        self.mu, self.kh, self.bw = mu, kh, bw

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
        # --- novelty gate calibration: how close are a benchmark's own queries to their kn nearest
        # training neighbours (leave-self-out)?  ref_d = q-th percentile of that, per benchmark.
        sb = np.zeros(N, dtype=np.float32)
        self.h = C.mean(1)                                # observed difficulty: fraction of models correct
        self.htr = np.zeros(N, dtype=np.float32)          # leave-self-out *predicted* difficulty
        for i in range(0, N, 2048):                       # chunked to bound memory on large pools
            S = self.E[i:i + 2048] @ self.E.T
            S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -2.0
            sb[i:i + 2048] = np.take_along_axis(S, _topk(S, self.kn), 1).mean(1)
            self.htr[i:i + 2048] = self.h[_topk(S, self.kh)].mean(1)
        self.ref = np.array([np.percentile(sb[inv == j], self.q) for j in range(len(u))], dtype=np.float32)
        # global (benchmark-macro-averaged) utilities = fallback for queries unlike anything seen
        w = 1.0 / cnt[inv]; w = w / w.sum()
        self.gA = (w[:, None] * self.UA).sum(0); self.gR = (w[:, None] * self.UR).sum(0)

    def score(self, q):
        X = q.emb.astype(np.float32)
        return np.concatenate([self._score(X[i:i + 1024]) for i in range(0, len(X), 1024)], 0)

    def _score(self, X):
        sims = X @ self.E.T
        Pd = self.D[_topk(sims, self.kd)].mean(1)
        pA = Pd @ self.muA; pR = Pd @ self.muR
        nn = _topk(sims, self.kA); A = (self.UA[nn].sum(1) + self.tA * pA) / (nn.shape[1] + self.tA)
        nn = _topk(sims, self.kR); R = (self.UR[nn].sum(1) + self.tR * pR) / (nn.shape[1] + self.tR)
        # difficulty-conditioned benchmark statistics: training queries of the (soft) predicted benchmark
        # whose predicted difficulty matches the query's, Gaussian kernel in difficulty
        hq = self.h[_topk(sims, self.kh)].mean(1)
        W = (Pd @ self.D.T) * np.exp(-0.5 * ((hq[:, None] - self.htr[None]) / self.bw) ** 2)
        W = W / np.clip(W.sum(1, keepdims=True), 1e-12, None)
        dh = W @ self.UA + self.b_ * (W @ self.UR)
        loc = (1 - self.mu) * (A + self.b_ * R) + self.mu * dh
        if not self.gate:
            return loc + 1e-4 * self.prior
        sb = np.take_along_axis(sims, _topk(sims, self.kn), 1).mean(1)
        z = np.clip((sb - Pd @ self.ref + self.off) / self.tau, -50, 50)
        lam = 1.0 / (1.0 + np.exp(-z))                    # ~1: in-distribution, ~0: novel query
        glo = self.gA + self.b_ * self.gR
        return lam[:, None] * loc + (1 - lam[:, None]) * glo[None] + 1e-4 * self.prior
