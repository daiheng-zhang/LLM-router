"""Ablation variants of results/r4/agent2/submission/router.py (same code, switches added), chosen with A2_VARIANT.
The default 'full' is the submitted router and reproduces its picks. Used through lrb_pipeline.py (LRB_ENV=A2_VARIANT=...).
  parts      full | knn | mlp | nca | knnmlp | knnnca | mlpnca            which of the three estimators are averaged
  loss       ncabce         the metric trained with binary cross-entropy on the soft-NN estimate instead of the routing loss
  control    ncainit        the metric at its random initialisation (0 training steps)
  in the average    fullbce / fullinit   the full router with the BCE-trained / untrained metric as its third member
  settings   nca1 / nca4    1 / 4 projections instead of 2;   ncat2 / ncat10   temperature 2 / 10 instead of 5;
             ncad32 / ncad512   projection dimension;   ncak80 / ncak320   neighbours in the learned space"""
import os, numpy as np, torch, torch.nn as nn
V = {'full': {}, 'knn': dict(w=(1, 0, 0), n_ens=0, n_nca=0), 'mlp': dict(w=(0, 1, 0), n_nca=0), 'nca': dict(w=(0, 0, 1), n_ens=0),
     'knnmlp': dict(w=(.5, .5, 0), n_nca=0), 'knnnca': dict(w=(.5, 0, .5), n_ens=0), 'mlpnca': dict(w=(0, .5, .5)),
     'ncabce': dict(w=(0, 0, 1), n_ens=0, loss='bce'), 'ncainit': dict(w=(0, 0, 1), n_ens=0, nca_steps=0),
     'fullbce': dict(loss='bce'), 'fullinit': dict(nca_steps=0),
     'nca1': dict(w=(0, 0, 1), n_ens=0, n_nca=1), 'nca4': dict(w=(0, 0, 1), n_ens=0, n_nca=4),
     'ncat2': dict(w=(0, 0, 1), n_ens=0, tau=2.0), 'ncat10': dict(w=(0, 0, 1), n_ens=0, tau=10.0),
     'ncad32': dict(w=(0, 0, 1), n_ens=0, nca_dim=32), 'ncad512': dict(w=(0, 0, 1), n_ens=0, nca_dim=512),
     'ncak80': dict(w=(0, 0, 1), n_ens=0, k_nca=80), 'ncak320': dict(w=(0, 0, 1), n_ens=0, k_nca=320)}


class Router:
    def __init__(self, k=160, hid=1024, drop=0.5, epochs=20, n_ens=4, wd=1e-4, lr=1e-3, nca_dim=128, nca_steps=300, nca_lr=3e-3,
                 nca_batch=512, n_nca=2, w=(1 / 3, 1 / 3, 1 / 3), loss='listwise', tau=5.0, k_nca=None):
        self.k, self.hid, self.drop, self.epochs, self.n_ens, self.wd, self.lr = k, hid, drop, epochs, n_ens, wd, lr
        self.nca_dim, self.nca_steps, self.nca_lr, self.nca_batch, self.n_nca, self.w = nca_dim, nca_steps, nca_lr, nca_batch, n_nca, w
        self.loss, self.tau, self.k_nca = loss, tau, k_nca or k
        for a, b in V[os.environ.get('A2_VARIANT', 'full')].items(): setattr(self, a, b)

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
                if self.loss == 'bce': loss = nn.functional.binary_cross_entropy(P, T[b])
                else: loss = -(torch.softmax(self.tau * torch.log(P / (1 - P)), 1) * T[b]).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                Wd = W.detach(); Z = X @ Wd
                self.Ws.append((Wd, Z, Z.pow(2).sum(1)))

    def score(self, q):
        Q = np.ascontiguousarray(q.emb, dtype=np.float32); k = min(self.k, len(self.E)); kn = min(self.k_nca, len(self.E))
        sims = Q @ self.E.T
        p_knn = self.Y[np.argpartition(-sims, k - 1, axis=1)[:, :k]].mean(1)
        with torch.no_grad():
            Xq = torch.tensor(Q, device=self.dev); T = torch.tensor(self.Y, device=self.dev)
            p_mlp = np.mean([torch.sigmoid(net(Xq)).cpu().numpy() for net in self.nets], 0) if self.nets else 0.0
            p_nca = []
            for Wd, Z, z2 in self.Ws:
                zq = Xq @ Wd; D2 = zq.pow(2).sum(1, keepdim=True) + z2[None] - 2 * zq @ Z.T
                nn_ = torch.topk(-D2, kn, 1).indices
                p_nca.append(T[nn_].mean(1).cpu().numpy())
            p_nca = np.mean(p_nca, 0) if p_nca else 0.0
        w = self.w
        return w[0] * p_knn + w[1] * p_mlp + w[2] * p_nca + 1e-4 * self.prior
