"""Two-view ensemble router: multi-output MLP ensemble (parametric) + multi-scale kNN (non-parametric).

p_j(x) = 0.5 * mean_{e=1..E} sigmoid(MLP_e(x))_j  +  0.5 * mean_{k in K} (mean of Y_.j over the k nearest training queries)
Both views estimate P(model j answers x correctly) from the query embedding; their errors are only partly
correlated (smooth global function shared across models vs. local averaging), so averaging lowers the variance of
the argmax. Nothing depends on model identities, the number of models, or benchmark names.
"""
import os, numpy as np, torch
import torch.nn as nn


class Router:
    def __init__(self, n_ens=None, epochs=20, hidden=256, drop=0.5, lr=1e-3, wd=1e-4, bs=256,
                 ks=(80, 160, 320), w_mlp=None):
        self.n_ens = int(os.environ.get('R_NENS', 10)) if n_ens is None else n_ens
        self.w_mlp = float(os.environ.get('R_WMLP', 0.5)) if w_mlp is None else w_mlp
        self.epochs, self.hidden, self.drop, self.lr, self.wd, self.bs, self.ks = epochs, hidden, drop, lr, wd, bs, ks

    def fit(self, tr, ctx):
        seed = int(ctx.get('seed', 0)); torch.set_num_threads(ctx.get('n_threads', 16))
        self.dev = ctx.get('device') or 'cpu'
        if self.dev.startswith('cuda') and not torch.cuda.is_available(): self.dev = 'cpu'
        Y = np.clip(np.nan_to_num(np.asarray(tr.Y, np.float32)), 0, 1)   # expected score = what AvgAcc counts
        self.Yn = Y; self.prior = Y.mean(0)
        self.E = torch.tensor(np.ascontiguousarray(tr.emb, dtype=np.float32), device=self.dev)
        self.Yt = torch.tensor(Y, device=self.dev)
        n, d = self.E.shape; M = Y.shape[1]
        self.nets = []
        if self.w_mlp > 0:
            g = torch.Generator(device='cpu'); g.manual_seed(seed)
            for e in range(self.n_ens):
                torch.manual_seed(seed * 1000 + e)
                f = nn.Sequential(nn.Linear(d, self.hidden), nn.GELU(), nn.Dropout(self.drop), nn.Linear(self.hidden, M)).to(self.dev)
                opt = torch.optim.AdamW(f.parameters(), lr=self.lr, weight_decay=self.wd)
                for _ in range(self.epochs):
                    perm = torch.randperm(n, generator=g).to(self.dev)
                    for b in range(0, n, self.bs):
                        idx = perm[b:b + self.bs]
                        loss = nn.functional.binary_cross_entropy_with_logits(f(self.E[idx]), self.Yt[idx])
                        opt.zero_grad(); loss.backward(); opt.step()
                f.eval(); self.nets.append(f)

    @torch.no_grad()
    def score(self, q):
        X = torch.tensor(np.ascontiguousarray(q.emb, dtype=np.float32), device=self.dev)
        out = torch.zeros(len(X), self.Yt.shape[1], device=self.dev)
        if self.w_mlp > 0:
            out += self.w_mlp * torch.stack([torch.sigmoid(f(X)) for f in self.nets]).mean(0)
        if self.w_mlp < 1:
            S = X @ self.E.T; kmax = min(max(self.ks), S.shape[1])
            idx = S.topk(kmax, dim=1).indices          # sorted by decreasing similarity
            Yn = self.Yt[idx]                          # [n, kmax, M]
            cs = Yn.cumsum(1)
            knn = torch.stack([cs[:, min(k, kmax) - 1] / min(k, kmax) for k in self.ks]).mean(0)
            out += (1 - self.w_mlp) * knn
        return out.double().cpu().numpy() + 1e-6 * self.prior
