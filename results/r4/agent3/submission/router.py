"""Shrunk similarity-kernel router with a prompt-length term (SKR-L). See NOTES.md.

score_j(x) = K_j(x) + lam * sum_d P(d|x) * acc_dj + g * sum_d P(d|x) * z_d(x) * b_dj
  K_j(x)  = sum_i w_i(x) Y_ij  with w = softmax(cos(x, x_i) / T) over the 1000 most similar training queries
            (Nadaraya-Watson estimate of model j's local accuracy; pools across benchmarks)
  P(d|x)  = share of benchmark d among the 10 nearest training queries (benchmark posterior; train.dataset used
            only as a grouping label in fit, never at routing time)
  acc_dj  = training accuracy of model j on benchmark d (the "dataset oracle" estimate)
  z_d(x)  = log prompt length standardised within benchmark d (clipped to +-3); b_dj = cov(z, Y_j) on benchmark d,
            shrunk by n_d/(n_d+300) and centred over models
The second term shrinks the local estimate toward its benchmark-level mean (two-level hierarchy); the third is an
observable within-benchmark difficulty covariate. Constants: T=0.08, lam=0.5, g=1.
Pool-agnostic: nothing depends on model identities, benchmark names or M. Deterministic (no randomness used).
"""
import os, numpy as np, torch


class Router:
    def __init__(self, T=None, lam=None, K=1000, k_post=10):
        # defaults T=0.08, lam=0.5; SKR_T / SKR_LAM env vars only for the ablations
        self.T = float(os.environ.get('SKR_T', 0.08)) if T is None else T
        self.lam = float(os.environ.get('SKR_LAM', 0.5)) if lam is None else lam
        self.g = float(os.environ.get('SKR_G', 1.0)); self.n0 = float(os.environ.get('SKR_N0', 300.0))
        self.K, self.k_post = K, k_post

    def fit(self, train, ctx):
        self.dev = ctx.get('device', 'cpu') if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(ctx.get('n_threads', 16))
        names, inv = np.unique(np.array(train.dataset), return_inverse=True)
        Y = (np.nan_to_num(train.Y) > 0.5).astype(np.float32)
        self.E = torch.tensor(np.ascontiguousarray(train.emb, dtype=np.float32), device=self.dev)
        self.Y = torch.tensor(Y, device=self.dev)
        self.inv = torch.tensor(inv, device=self.dev)
        self.D = len(names)
        self.acc = torch.tensor(np.stack([Y[inv == j].mean(0) for j in range(self.D)]), device=self.dev)
        self.prior = self.Y.mean(0)
        # prompt-length slopes: per benchmark d, z = standardised log prompt length; b_dj = cov(z, Y_j) shrunk by
        # n_d / (n_d + n0) and centred over models (only relative effects can change the ranking)
        L = np.log(np.array([max(len(p), 1) for p in train.prompt], dtype=np.float64))
        st, B = [], []
        for j in range(self.D):
            m = inv == j; mu, sd = L[m].mean(), L[m].std() + 1e-9; z = (L[m] - mu) / sd
            b = (z[:, None] * (Y[m] - Y[m].mean(0))).mean(0) * m.sum() / (m.sum() + self.n0)
            st.append((mu, sd)); B.append(b - b.mean())
        self.lst = torch.tensor(np.array(st), dtype=torch.float32, device=self.dev)   # [D, 2]
        self.B = torch.tensor(np.array(B), dtype=torch.float32, device=self.dev)       # [D, M]

    @torch.no_grad()
    def score(self, q):
        out = []
        Q = torch.tensor(np.ascontiguousarray(q.emb, dtype=np.float32), device=self.dev)
        n = self.E.shape[0]; K = min(self.K, n); kp = min(self.k_post, n)
        Lq = torch.tensor(np.log(np.array([max(len(p), 1) for p in q.prompt], dtype=np.float64)),
                          dtype=torch.float32, device=self.dev)
        for s in range(0, len(Q), 2048):
            sims = Q[s:s + 2048] @ self.E.T
            v, i = torch.topk(sims, K, dim=1)                      # sorted, deterministic
            w = torch.softmax(v / self.T, dim=1)
            loc = torch.einsum('nk,nkm->nm', w, self.Y[i])
            P = torch.zeros(len(v), self.D, device=self.dev)
            P.scatter_add_(1, self.inv[i[:, :kp]], torch.full((len(v), kp), 1.0 / kp, device=self.dev))
            z = ((Lq[s:s + 2048, None] - self.lst[None, :, 0]) / self.lst[None, :, 1]).clamp(-3, 3)   # [n, D]
            adj = torch.einsum('nd,nd,dm->nm', P, z, self.B)
            out.append(loc + self.lam * (P @ self.acc) + self.g * adj + 1e-4 * self.prior)
        return torch.cat(out).double().cpu().numpy()
