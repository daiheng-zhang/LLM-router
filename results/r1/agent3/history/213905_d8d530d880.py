"""Gated multi-scale decision-theoretic router (see NOTES.md).

local_m(x) = 0.5*KNN_acc_m(x; k_loc) + 0.5*KMeansCluster_acc_m(x; K=32)   [default]
             (optional: MLP blend, rare-credit term lam*RareCredit_m(x; k_big) -- off by default)
global_m   = macro-avg (over training benchmarks) accuracy_m + lam*macro-avg rare credit_m
c(x)       = sigmoid((mean top-k_loc cosine sim(x, train) - s0)/tau)   # "is x in a known region?"
score_m(x) = c(x)*local_m(x) + (1-c(x))*global_m
s0 is calibrated in fit(): median of the same similarity statistic computed for each training query
against training queries of OTHER benchmarks (what an unseen-benchmark query looks like).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class Router:
    def __init__(self, k_loc_frac=80 / 6417, k_big_frac=320 / 6417, lam=0.0, a=0.5, use_mlp=False,
                 gate=True, tau=0.04, s0_q=50, mlp_kw=None, purity=False, p0=0.5, ptau=0.05, km_K=32, km_w=0.5):
        self.k_loc_frac = k_loc_frac; self.k_big_frac = k_big_frac; self.lam = lam; self.a = a
        self.use_mlp = use_mlp; self.gate = gate; self.tau = tau; self.s0_q = s0_q
        self.km_K = km_K; self.km_w = km_w
        self.purity = purity; self.p0 = p0; self.ptau = ptau
        self.mlp_kw = mlp_kw if mlp_kw is not None else dict(epochs=20, rare_w=2.0)

    def _topk(self, sims, k):
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(sims, nn, 1)
        o = np.argsort(-s, axis=1, kind='stable')
        return np.take_along_axis(nn, o, 1), np.take_along_axis(s, o, 1)

    def fit(self, train, ctx):
        self.E = train.emb.astype(np.float32)
        self.Y = train.Y.astype(np.float32)
        n, M = self.Y.shape
        C = (self.Y > 0.5).astype(np.float32)
        nc = C.sum(1)
        rare = ((nc >= 1) & (nc <= 3)).astype(np.float32)
        self.CR = C * rare[:, None]               # credit only for rare-query solves
        self.k_loc = int(np.clip(round(self.k_loc_frac * n), 10, n - 1))
        self.k_big = int(np.clip(round(self.k_big_frac * n), self.k_loc, n - 1))
        d = np.array(train.dataset) if train.dataset is not None else np.zeros(n, dtype=object)
        groups = sorted(set(d))
        self.gid = np.searchsorted(np.array(groups, dtype=object), d) if len(groups) > 1 else np.zeros(n, int)
        self.n_groups = len(groups)
        # macro (benchmark-balanced) global prior, the "best single model" fallback
        self.prior = np.mean([self.Y[d == g].mean(0) for g in groups], 0)
        self.rprior = np.mean([self.CR[d == g].mean(0) for g in groups], 0)
        # calibrate gate threshold: similarity of training queries to OTHER benchmarks
        self.s0 = None
        if self.gate and len(groups) > 1:
            ms = []
            for g in groups:
                mi = d == g; mo = ~mi
                k = min(self.k_loc, int(mo.sum()) - 1)
                sims = self.E[mi] @ self.E[mo].T
                _, s = self._topk(sims, k)
                ms.append(s.mean(1))
            self.s0 = float(np.percentile(np.concatenate(ms), self.s0_q))
        self.km = None
        if self.km_K:   # optional coarse-scale local estimate (k-means cluster accuracy)
            from sklearn.cluster import KMeans
            self.km = KMeans(min(self.km_K, n), n_init=3, random_state=ctx.get('seed', 0)).fit(self.E)
            lab = self.km.labels_
            self.km_acc = np.stack([self.Y[lab == c].mean(0) if (lab == c).any() else self.prior
                                    for c in range(self.km.n_clusters)])
        self.mlp = None
        if self.use_mlp:
            import torch
            from mlp_core import train_mlp
            torch.set_num_threads(ctx.get('n_threads', 8))
            self.mlp = train_mlp(self.E, self.Y, seed=ctx.get('seed', 0), dev=ctx.get('device', 'cpu'), **self.mlp_kw)

    def score(self, q):
        X = q.emb.astype(np.float32)
        sims = X @ self.E.T
        nn, s = self._topk(sims, self.k_big)
        loc = self.Y[nn[:, :self.k_loc]].mean(1)
        if self.km is not None:
            loc = (1 - self.km_w) * loc + self.km_w * self.km_acc[self.km.predict(X)]
        local = loc if self.mlp is None else self.a * loc + (1 - self.a) * self.mlp(X)
        glob = self.prior[None, :].copy()
        if self.lam:
            local = local + self.lam * self.CR[nn].mean(1)
            glob = glob + self.lam * self.rprior[None, :]
        if self.s0 is not None:
            c = 1 / (1 + np.exp(-(s[:, :self.k_loc].mean(1) - self.s0) / self.tau))
            if self.purity:
                # share of the local neighbourhood that comes from its majority training benchmark
                lab = self.gid[nn[:, :self.k_loc]]
                pur = np.stack([(lab == g).mean(1) for g in range(self.n_groups)], 1).max(1)
                c = c / (1 + np.exp(-(pur - self.p0) / self.ptau))
            c = c[:, None]
            out = c * local + (1 - c) * glob
        else:
            out = local
        return out + 1e-4 * self.prior
