"""Multi-scale decision-theoretic router (see NOTES.md).

score_m(x) = 0.5*KNN_acc_m(x; k_loc) + 0.5*MLP_m(x)            # local capability estimate P(y_m=1|x)
           + lam * mean_{i in N_kbig(x)} [ y_im * 1(query i is rare) ]   # broad-scale rare-expert term
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlp_core import train_mlp


class Router:
    def __init__(self, k_loc_frac=80 / 6417, k_big_frac=320 / 6417, lam=1.0, a=0.5, use_mlp=True,
                 mlp_kw=None):
        self.k_loc_frac = k_loc_frac; self.k_big_frac = k_big_frac; self.lam = lam; self.a = a
        self.use_mlp = use_mlp
        self.mlp_kw = mlp_kw if mlp_kw is not None else dict(epochs=20, rare_w=2.0)

    def fit(self, train, ctx):
        import torch
        torch.set_num_threads(ctx.get('n_threads', 8))
        self.E = train.emb.astype(np.float32)
        self.Y = train.Y.astype(np.float32)
        n, M = self.Y.shape
        C = (self.Y > 0.5).astype(np.float32)
        nc = C.sum(1)
        rare = ((nc >= 1) & (nc <= 3)).astype(np.float32)
        self.CR = C * rare[:, None]               # credit only for rare-query solves
        self.k_loc = int(np.clip(round(self.k_loc_frac * n), 10, n))
        self.k_big = int(np.clip(round(self.k_big_frac * n), self.k_loc, n))
        self.prior = self.Y.mean(0)
        self.mlp = None
        if self.use_mlp:
            dev = ctx.get('device', 'cpu')
            self.mlp = train_mlp(self.E, self.Y, seed=ctx.get('seed', 0), dev=dev, **self.mlp_kw)

    def score(self, q):
        X = q.emb.astype(np.float32)
        sims = X @ self.E.T
        kb = self.k_big
        nn = np.argpartition(-sims, kb - 1, axis=1)[:, :kb]
        s = np.take_along_axis(sims, nn, 1)
        order = np.argsort(-s, axis=1, kind='stable')
        nn = np.take_along_axis(nn, order, 1)
        loc = self.Y[nn[:, :self.k_loc]].mean(1)
        rare_term = self.CR[nn].mean(1)
        base = loc if self.mlp is None else self.a * loc + (1 - self.a) * self.mlp(X)
        return base + self.lam * rare_term + 1e-4 * self.prior
