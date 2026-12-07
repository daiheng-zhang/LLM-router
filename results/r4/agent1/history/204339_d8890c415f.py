"""Duel router: multi-scale kNN shortlist + pairwise duels on disagreement neighbourhoods.

1. Shortlist: p_j(x) = mean over k in {80,160,320} of model j's mean score on the k nearest training queries
   (cosine on the query embedding). Take the top-C (C=3) models.
2. Duels: for each candidate pair (a, b), walk the training queries in order of similarity to x and keep only those
   where exactly one of a, b is correct (rows where both are right or both wrong say nothing about a vs b). The r-th
   such row gets weight exp(-r/K) (K=25). Win rate of a over b = (sum w*[a correct] + 0.5) / (sum w + 1).
3. Rank candidates by the sum of their centred win rates (Copeland/Borda), the rest by p_j.
Why: argmax over 20 noisy per-model means is variance-limited. A duel spends the whole evidence budget on the rows
that separate the two finalists and adapts the neighbourhood per pair (more distant rows when the pair rarely disagrees).
Pool-agnostic, no learned parameters, deterministic.
"""
import os, numpy as np, torch


class Router:
    def __init__(self, ks=(80, 160, 320), C=None, K=None):
        self.ks = ks
        self.C = int(os.environ.get('R_DUELC', 3)) if C is None else C
        self.K = float(os.environ.get('R_DUELK', 25)) if K is None else K

    def fit(self, tr, ctx):
        torch.set_num_threads(ctx.get('n_threads', 16))
        self.dev = ctx.get('device') or 'cpu'
        if self.dev.startswith('cuda') and not torch.cuda.is_available(): self.dev = 'cpu'
        Y = np.clip(np.nan_to_num(np.asarray(tr.Y, np.float64)), 0, 1)
        self.prior = torch.tensor(Y.mean(0), device=self.dev)
        self.E = torch.tensor(np.ascontiguousarray(tr.emb, dtype=np.float32), device=self.dev)
        self.Y = torch.tensor(Y, device=self.dev)
        self.Yb = self.Y > 0.5

    @torch.no_grad()
    def score(self, q, chunk=256):
        X = torch.tensor(np.ascontiguousarray(q.emb, dtype=np.float32), device=self.dev)
        n = self.E.shape[0]; out = []
        for s0 in range(0, len(X), chunk):
            S = X[s0:s0 + chunk] @ self.E.T
            order = torch.sort(S, dim=1, descending=True, stable=True).indices
            cs = self.Y[order[:, :min(max(self.ks), n)]].cumsum(1)
            base = torch.stack([cs[:, min(k, n) - 1] / min(k, n) for k in self.ks]).mean(0) + 1e-6 * self.prior
            C = min(self.C, base.shape[1]); res = base.clone()
            if C >= 2:
                cand = base.topk(C, 1).indices
                Yc = self.Yb[order[:, :, None], cand[:, None, :]]          # [b, n, C]
                sc = torch.zeros(len(S), C, device=self.dev, dtype=torch.float64)
                for i in range(C):
                    for j in range(i + 1, C):
                        ya, yb = Yc[:, :, i], Yc[:, :, j]; dis = (ya != yb).double()
                        w = dis * torch.exp(-dis.cumsum(1) / self.K)
                        wr = ((w * ya.double()).sum(1) + 0.5) / (w.sum(1) + 1.0) - 0.5
                        sc[:, i] += wr; sc[:, j] -= wr
                res = base - 10.0
                res.scatter_(1, cand, 2.0 + sc + 1e-6 * base.gather(1, cand))
            out.append(res)
        return torch.cat(out).cpu().numpy()
