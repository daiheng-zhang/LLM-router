"""Ensemble shortlist + pairwise duels on disagreement neighbourhoods.

1. Shortlist score p_j(x) = 0.5 * mean of 10 multi-output MLPs (sigmoid) + 0.5 * mean over k in {80,160,320} of model
   j's mean score on the k nearest training queries (cosine on the query embedding).
2. Take the top-C (C=3) models. For each pair (a, b), walk the training queries in order of similarity to x and keep
   the first K=40 on which exactly one of a, b is correct. Win rate of a over b = (#a wins + 0.5) / (#kept + 1).
3. Rank the C candidates by their summed centred win rates (Copeland/Borda); the other models follow by p_j.
Why: top-1 over 20 noisy per-model means is variance-limited. A duel spends the evidence only on rows that separate
the two finalists, and its neighbourhood adapts per pair. Pool-agnostic: no model/benchmark names or indices.
"""
import os, numpy as np, torch
import torch.nn as nn


class Router:
    def __init__(self, n_ens=None, epochs=20, hidden=256, drop=0.5, lr=1e-3, wd=1e-4, bs=256,
                 ks=(80, 160, 320), w_mlp=None, duel_c=None, duel_k=None):
        self.duel_c = int(os.environ.get('R_DUELC', 3)) if duel_c is None else duel_c
        self.duel_k = int(os.environ.get('R_DUELK', 40)) if duel_k is None else duel_k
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
        base = out.double() + 1e-6 * torch.tensor(self.prior, device=self.dev, dtype=torch.float64)
        if self.duel_c < 2: return base.cpu().numpy()
        return self._duel(X, base).cpu().numpy()

    def _duel(self, X, base, chunk=256):
        # Pairwise duels among the top-C candidates: win rate of a over b on the K nearest training queries
        # where exactly one of the two is correct (Copeland-style sum of centred win rates).
        C = min(self.duel_c, base.shape[1]); K = self.duel_k; out = base.clone()
        Ytr = self.Yt > 0.5
        for s0 in range(0, len(X), chunk):
            Xb = X[s0:s0 + chunk]; Bb = base[s0:s0 + chunk]
            order = (Xb @ self.E.T).argsort(1, descending=True)              # [b, n]
            cand = Bb.topk(C, 1).indices                                     # [b, C]
            Yc = Ytr[order[:, :, None], cand[:, None, :]]                    # [b, n, C]
            sc = torch.zeros(len(Xb), C, device=self.dev, dtype=torch.float64)
            for i in range(C):
                for j in range(i + 1, C):
                    ya, yb = Yc[:, :, i], Yc[:, :, j]; dis = ya != yb
                    m = dis & (dis.cumsum(1) <= K)
                    win = (m & ya).sum(1).double(); n = m.sum(1).double()
                    wr = (win + 0.5) / (n + 1.0) - 0.5
                    sc[:, i] += wr; sc[:, j] -= wr
            top = torch.full_like(Bb, -10.0)
            top.scatter_(1, cand, 2.0 + sc + 1e-6 * Bb.gather(1, cand))
            out[s0:s0 + chunk] = torch.where(top > -10.0, top, Bb - 10.0)
        return out
