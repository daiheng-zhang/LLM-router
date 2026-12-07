"""KNN + MLP-ensemble blend router. See NOTES.md.

score_j(x) = 0.5 * KNN_j(x) + 0.5 * MLP_j(x)
  KNN_j(x): mean correctness of model j over the k=160 nearest training queries (cosine on the embedding).
  MLP_j(x): mean over an ensemble of small MLPs (multi-label, one sigmoid output per model, plus an auxiliary
            benchmark-classification head used only in training) of the predicted P(model j correct | x).
Pool-agnostic: nothing depends on model identities or benchmark names; train.dataset only sizes an auxiliary
head whose loss weight is 0 (kept so that results match the evaluated version exactly).
"""
import numpy as np, torch, torch.nn as nn


class Router:
    def __init__(self, k=160, hid=1024, drop=0.5, epochs=20, n_ens=4, wd=1e-4, lr=1e-3, aux=0.0, w_knn=0.5):
        self.k, self.hid, self.drop, self.epochs, self.n_ens = k, hid, drop, epochs, n_ens
        self.wd, self.lr, self.aux, self.w_knn = wd, lr, aux, w_knn

    def fit(self, tr, ctx):
        seed = int(ctx.get('seed', 0)); torch.set_num_threads(ctx.get('n_threads', 16))
        dev = ctx.get('device', 'cpu'); self.dev = dev if (dev == 'cuda' and torch.cuda.is_available()) else 'cpu'
        self.E = np.ascontiguousarray(tr.emb, dtype=np.float32)
        self.Y = (np.nan_to_num(tr.Y) > 0.5).astype(np.float32); self.prior = self.Y.mean(0)
        n, M = self.Y.shape; d = self.E.shape[1]
        ds = tr.dataset if tr.dataset is not None else ['all'] * n
        _, inv = np.unique(np.array(ds), return_inverse=True); D = int(inv.max()) + 1
        X = torch.tensor(self.E, device=self.dev); T = torch.tensor(self.Y, device=self.dev)
        B = torch.tensor(inv, device=self.dev)
        self.nets = []
        for e in range(self.n_ens):
            g = torch.Generator(device='cpu').manual_seed(1000 * seed + e)
            torch.manual_seed(1000 * seed + e)
            net = nn.Sequential(nn.Dropout(self.drop), nn.Linear(d, self.hid), nn.GELU(), nn.Dropout(self.drop),
                                nn.Linear(self.hid, M + D)).to(self.dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            for _ in range(self.epochs):
                perm = torch.randperm(n, generator=g).to(self.dev)
                for bi in range(0, n, 512):
                    idx = perm[bi:bi + 512]; o = net(X[idx])
                    loss = nn.functional.binary_cross_entropy_with_logits(o[:, :M], T[idx])
                    if self.aux > 0: loss = loss + self.aux * nn.functional.cross_entropy(o[:, M:], B[idx])
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); self.nets.append(net)
        self.M = M

    def score(self, q):
        Q = np.ascontiguousarray(q.emb, dtype=np.float32)
        sims = Q @ self.E.T; k = min(self.k, sims.shape[1])
        nn_ = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        p_knn = self.Y[nn_].mean(1)
        with torch.no_grad():
            Xq = torch.tensor(Q, device=self.dev)
            p_mlp = np.mean([torch.sigmoid(net(Xq)[:, :self.M]).cpu().numpy() for net in self.nets], 0)
        return self.w_knn * p_knn + (1 - self.w_knn) * p_mlp + 1e-4 * self.prior
