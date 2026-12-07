"""Benchmark-shrunk multi-scale KNN router (BSK).  See NOTES.md.

For a query x (embedding e, cosine similarity to the training queries):
  P(b|x)   benchmark posterior = label share among the 20 nearest training queries (train.dataset is used only in fit)
  A[b,j]   accuracy of model j on training benchmark b;  prior_j(x) = sum_b P(b|x) A[b,j]
  L_k,j(x) number of the k nearest training queries that model j answers correctly
  s_j(x)   = mean over k in {40, 80, 160} of (L_k,j(x) + k * prior_j(x)) / (2k)
           i.e. a Beta-binomial posterior mean of model j's local accuracy, with a prior of strength k centred on
           its benchmark accuracy, averaged over three neighbourhood scales.
Pool-agnostic: nothing depends on model identities or benchmark names. Deterministic (no randomness at all).
"""
import numpy as np, torch


class Router:
    def __init__(self, ks=(40, 80, 160), k_post=20, tau_ratio=1.0):
        self.ks, self.k_post, self.tau_ratio = ks, k_post, tau_ratio

    def fit(self, train, ctx):
        torch.manual_seed(ctx.get('seed', 0))
        self.dev = 'cuda' if (ctx.get('device', 'cpu') == 'cuda' and torch.cuda.is_available()) else 'cpu'
        self.E = torch.tensor(np.ascontiguousarray(train.emb, dtype=np.float32), device=self.dev)
        self.Y = (np.nan_to_num(np.asarray(train.Y, dtype=np.float32)) > 0.5).astype(np.float64)
        if train.dataset is not None:
            names, self.lab = np.unique(np.array(train.dataset), return_inverse=True)
        else:
            self.lab = np.zeros(len(self.Y), int)
        self.D = int(self.lab.max()) + 1
        self.A = np.stack([self.Y[self.lab == b].mean(0) for b in range(self.D)])

    def score(self, q):
        n_tr = self.E.shape[0]
        kmax = min(max(max(self.ks), self.k_post), n_tr)
        Q = torch.tensor(np.ascontiguousarray(q.emb, dtype=np.float32), device=self.dev)
        out = []
        for i in range(0, len(Q), 2048):
            sims = Q[i:i + 2048] @ self.E.T
            _, nn = sims.topk(kmax, dim=1)          # sorted by decreasing similarity
            nn = nn.cpu().numpy()
            kp = min(self.k_post, n_tr)
            labs = self.lab[nn[:, :kp]]
            P = np.stack([(labs == b).mean(1) for b in range(self.D)], 1)
            prior = P @ self.A
            cs = np.cumsum(self.Y[nn], axis=1)       # [n, kmax, M]
            s = 0
            for k in self.ks:
                k = min(k, n_tr); tau = self.tau_ratio * k
                s = s + (cs[:, k - 1] + tau * prior) / (k + tau)
            out.append(s / len(self.ks) + 1e-6 * self.A.mean(0))
        return np.concatenate(out)
