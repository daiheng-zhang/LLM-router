"""v2: KNN-160 + MLP ensemble + KNN in a routing-trained metric (listwise NCA). See NOTES.md.

score_j(x) = ( KNN_j(x) + MLP_j(x) + NCAKNN_j(x) ) / 3
  KNN_j    : mean correctness of model j over the 160 nearest training queries (cosine, raw embedding).
  MLP_j    : mean of 4 MLPs (multi-label BCE) -> P(model j correct | x).
  NCAKNN_j : mean correctness over the 160 nearest training queries in a learned space z = W x (3584 -> 128).
             W is trained so that the leave-one-out *soft* nearest-neighbour estimate
             P_i = sum_k softmax_k(-|z_i - z_k|^2) Y_k  makes a good routing decision:
             loss = - sum_j softmax_j(5 * logit P_ij) * Y_ij   (expected accuracy of a soft argmax).
             Averaged over 2 independently trained projections.
Pool-agnostic: nothing depends on model identities or benchmark names.
"""
import numpy as np, torch, torch.nn as nn


class Router:
    def __init__(self, k=160, hid=1024, drop=0.5, epochs=20, n_ens=4, wd=1e-4, lr=1e-3,
                 nca_dim=128, nca_steps=300, nca_lr=3e-3, nca_batch=512, n_nca=2, w=(1 / 3, 1 / 3, 1 / 3)):
        self.k, self.hid, self.drop, self.epochs, self.n_ens, self.wd, self.lr = k, hid, drop, epochs, n_ens, wd, lr
        self.nca_dim, self.nca_steps, self.nca_lr, self.nca_batch, self.n_nca, self.w = nca_dim, nca_steps, nca_lr, nca_batch, n_nca, w

    def fit(self, tr, ctx):
        seed = int(ctx.get('seed', 0)); torch.set_num_threads(ctx.get('n_threads', 16))
        dev = ctx.get('device', 'cpu'); self.dev = dev if (dev == 'cuda' and torch.cuda.is_available()) else 'cpu'
        self.E = np.ascontiguousarray(tr.emb, dtype=np.float32)
        self.Y = (np.nan_to_num(tr.Y) > 0.5).astype(np.float32); self.prior = self.Y.mean(0)
        n, M = self.Y.shape; d = self.E.shape[1]; self.M = M
        X = torch.tensor(self.E, device=self.dev); T = torch.tensor(self.Y, device=self.dev)
        # --- MLP ensemble
        self.nets = []
        for e in range(self.n_ens):
            g = torch.Generator(device='cpu').manual_seed(1000 * seed + e); torch.manual_seed(1000 * seed + e)
            net = nn.Sequential(nn.Dropout(self.drop), nn.Linear(d, self.hid), nn.GELU(), nn.Dropout(self.drop),
                                nn.Linear(self.hid, M)).to(self.dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            for _ in range(self.epochs):
                perm = torch.randperm(n, generator=g).to(self.dev)
                for bi in range(0, n, 512):
                    idx = perm[bi:bi + 512]
                    loss = nn.functional.binary_cross_entropy_with_logits(net(X[idx]), T[idx])
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); self.nets.append(net)
        # --- routing-trained metrics (listwise NCA)
        self.Ws = []; bsz = min(self.nca_batch, n - 1)
        for r in range(self.n_nca):
            g = torch.Generator(device='cpu').manual_seed(7919 * seed + 31 * r + 1)
            W = nn.Parameter((torch.randn(d, self.nca_dim, generator=g) * 0.05).to(self.dev))
            opt = torch.optim.Adam([W], lr=self.nca_lr); ar = torch.arange(bsz, device=self.dev)
            for _ in range(self.nca_steps):
                b = torch.randint(0, n, (bsz,), generator=g).to(self.dev)
                Z = X @ W; zb = Z[b]
                D2 = zb.pow(2).sum(1, keepdim=True) + Z.pow(2).sum(1)[None] - 2 * zb @ Z.T
                D2[ar, b] = 1e9                                   # leave-one-out
                P = (torch.softmax(-D2, 1) @ T).clamp(1e-4, 1 - 1e-4)
                loss = -(torch.softmax(5 * torch.log(P / (1 - P)), 1) * T[b]).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                Wd = W.detach(); Z = X @ Wd
                self.Ws.append((Wd, Z, Z.pow(2).sum(1)))

    def score(self, q):
        Q = np.ascontiguousarray(q.emb, dtype=np.float32); k = min(self.k, len(self.E))
        sims = Q @ self.E.T
        p_knn = self.Y[np.argpartition(-sims, k - 1, axis=1)[:, :k]].mean(1)
        with torch.no_grad():
            Xq = torch.tensor(Q, device=self.dev); T = torch.tensor(self.Y, device=self.dev)
            p_mlp = np.mean([torch.sigmoid(net(Xq)).cpu().numpy() for net in self.nets], 0) if self.nets else 0.0
            p_nca = []
            for Wd, Z, z2 in self.Ws:
                zq = Xq @ Wd; D2 = zq.pow(2).sum(1, keepdim=True) + z2[None] - 2 * zq @ Z.T
                nn_ = torch.topk(-D2, k, 1).indices
                p_nca.append(T[nn_].mean(1).cpu().numpy())
            p_nca = np.mean(p_nca, 0)
        w = self.w
        return w[0] * p_knn + w[1] * p_mlp + w[2] * p_nca + 1e-4 * self.prior
