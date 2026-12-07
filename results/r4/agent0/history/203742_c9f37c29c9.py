"""Heterogeneous probability ensemble router (HPE).  See NOTES.md.

Three estimators of p_j(x) = P(model j answers query x correctly), each with a different bias/variance profile,
are averaged with equal weights; the row ranking of the average is the routing order.
  (1) BSK  benchmark-shrunk KNN: Beta-binomial posterior mean of model j's accuracy on the k nearest training
           queries, prior of strength k centred on its accuracy on the query's benchmark, where the benchmark
           posterior P(b|x) is the label share among the 20 nearest training queries (train.dataset only used in fit).
  (2) LR   per-model logistic regression on the embedding (fitted jointly for all models, L2, L-BFGS).
  (3) KM   k-means cell accuracy (Avengers-style), averaged over several k-means partitions (seeded from ctx).
Pool-agnostic: nothing depends on model identities or benchmark names.
"""
import os
import numpy as np, torch
from sklearn.cluster import KMeans

CFG = dict(k=int(os.environ.get('HPE_K', 80)), w=tuple(float(x) for x in os.environ.get('HPE_W', '1,1,1').split(',')),
           wd=float(os.environ.get('HPE_WD', 1e-2)), K=int(os.environ.get('HPE_KM', 32)), n_km=int(os.environ.get('HPE_NKM', 4)))


class Router:
    def __init__(self, k=CFG['k'], k_post=20, weights=CFG['w'], wd=CFG['wd'], K=CFG['K'], n_km=CFG['n_km']):
        self.k, self.k_post, self.w, self.wd, self.K, self.n_km = k, k_post, weights, wd, K, n_km

    def fit(self, train, ctx):
        seed = int(ctx.get('seed', 0)); torch.manual_seed(seed); np.random.seed(seed)
        torch.set_num_threads(int(ctx.get('n_threads', 16)))
        self.dev = 'cuda' if (ctx.get('device', 'cpu') == 'cuda' and torch.cuda.is_available()) else 'cpu'
        X = np.ascontiguousarray(train.emb, dtype=np.float32)
        self.E = torch.tensor(X, device=self.dev)
        self.Y = (np.nan_to_num(np.asarray(train.Y, dtype=np.float32)) > 0.5).astype(np.float64)
        n, M = self.Y.shape
        lab = np.unique(np.array(train.dataset), return_inverse=True)[1] if train.dataset is not None else np.zeros(n, int)
        self.lab = lab; self.D = int(lab.max()) + 1
        self.A = np.stack([self.Y[lab == b].mean(0) for b in range(self.D)])
        self.prior = self.Y.mean(0)
        # (2) joint per-model logistic regression
        if self.w[1] > 0:
            Yt = torch.tensor(self.Y, device=self.dev, dtype=torch.float32)
            W = torch.zeros(X.shape[1], M, device=self.dev, requires_grad=True)
            b = torch.zeros(M, device=self.dev, requires_grad=True)
            opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn='strong_wolfe')
            def clo():
                opt.zero_grad()
                l = torch.nn.functional.binary_cross_entropy_with_logits(self.E @ W * 10 + b, Yt) + self.wd * (W ** 2).sum()
                l.backward(); return l
            opt.step(clo)
            self.W, self.b = W.detach(), b.detach()
        # (3) several k-means partitions
        self.kms = []
        if self.w[2] > 0:
            K = min(self.K, n)
            for r in range(self.n_km):
                km = KMeans(K, n_init=2, random_state=seed * self.n_km + r).fit(X); cl = km.labels_
                acc = np.stack([self.Y[cl == c].mean(0) if (cl == c).any() else self.prior for c in range(K)])
                self.kms.append((km, acc))

    def components(self, q):
        Q = torch.tensor(np.ascontiguousarray(q.emb, dtype=np.float32), device=self.dev)
        n_tr = self.E.shape[0]; k = min(self.k, n_tr); kp = min(self.k_post, n_tr); kmax = max(k, kp)
        bsk = []
        for i in range(0, len(Q), 2048):
            _, nn = (Q[i:i + 2048] @ self.E.T).topk(kmax, dim=1); nn = nn.cpu().numpy()
            labs = self.lab[nn[:, :kp]]
            P = np.stack([(labs == b).mean(1) for b in range(self.D)], 1)
            bsk.append((self.Y[nn[:, :k]].sum(1) + k * (P @ self.A)) / (2 * k))
        out = {'bsk': np.concatenate(bsk)}
        if self.w[1] > 0:
            with torch.no_grad(): out['lr'] = torch.sigmoid(Q @ self.W * 10 + self.b).double().cpu().numpy()
        if self.w[2] > 0:
            out['km'] = np.mean([acc[km.predict(q.emb.astype(km.cluster_centers_.dtype))] for km, acc in self.kms], 0)
        return out

    def score(self, q):
        c = self.components(q); names = ['bsk', 'lr', 'km']
        s = sum(self.w[i] * c[nm] for i, nm in enumerate(names) if self.w[i] > 0) / sum(self.w)
        return s + 1e-6 * self.prior
