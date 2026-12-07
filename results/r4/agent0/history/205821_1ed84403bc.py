"""LGK: local + global probability averaging, global part = kernel ridge regression.  See NOTES.md.

Two estimates of p_j(x) = P(model j answers query x correctly), with opposite bias/variance profiles, are averaged
with equal weights; the row ranking of the average is the routing order.
  (1) BSK  benchmark-shrunk KNN (local): Beta-binomial posterior mean of model j's accuracy on the k=80 nearest
           training queries (cosine), with a prior of strength k centred on model j's accuracy on the query's
           benchmark; P(b|x) = label share among the 20 nearest training queries (train.dataset only used in fit):
               bsk_j(x) = (#correct_j in kNN(x) + k * sum_b P(b|x) A[b, j]) / (2k)
  (2) KRR  kernel ridge regression of the 0/1 correctness vector on the embedding (global, smooth, closed form):
           kernel exp((cos - 1) / 0.2), ridge 10, centred on the mean accuracy of each model.
  score_j(x) = 0.5 * bsk_j(x) + 0.5 * krr_j(x)
  (LGA_GLOBAL=lr swaps KRR for a joint per-model logistic regression = the earlier LGA router.)
Pool-agnostic: nothing depends on model identities, benchmark names or M. Deterministic (no randomness).
"""
import os
import numpy as np, torch


class Router:
    def __init__(self, k=int(os.environ.get('LGA_K', 80)), k_post=20, wd=float(os.environ.get('LGA_WD', 1e-2)),
                 w_lr=float(os.environ.get('LGA_WLR', 0.5)), tau=float(os.environ.get('LGA_TAU', 1.0)),
                 glob=os.environ.get('LGA_GLOBAL', 'krr'), h=float(os.environ.get('LGK_H', 0.2)), lam=float(os.environ.get('LGK_LAM', 10.0))):
        self.k, self.k_post, self.wd, self.w_lr, self.tau = k, k_post, wd, w_lr, tau
        self.glob, self.h, self.lam = glob, h, lam   # tau: prior strength / k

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
        self.A = np.stack([self.Y[lab == b].mean(0) for b in range(self.D)])   # [D, M] benchmark accuracies
        self.prior = self.Y.mean(0)
        if self.w_lr > 0 and self.glob == 'krr':   # kernel ridge regression, exp((cos-1)/h) kernel
            Et = self.E.double(); Kt = torch.exp((Et @ Et.T - 1) / self.h)
            Yt = torch.tensor(self.Y, device=self.dev, dtype=torch.float64); self.mu = Yt.mean(0)
            self.alpha = torch.linalg.solve(Kt + self.lam * torch.eye(n, device=self.dev, dtype=torch.float64), Yt - self.mu)
            del Kt
        elif self.w_lr > 0:   # joint per-model logistic regression (deterministic: zero init, full-batch L-BFGS)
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

    def components(self, q):
        Q = torch.tensor(np.ascontiguousarray(q.emb, dtype=np.float32), device=self.dev)
        n_tr = self.E.shape[0]; k = min(self.k, n_tr); kp = min(self.k_post, n_tr); kmax = max(k, kp)
        bsk = []
        for i in range(0, len(Q), 2048):
            _, nn = (Q[i:i + 2048] @ self.E.T).topk(kmax, dim=1); nn = nn.cpu().numpy()
            labs = self.lab[nn[:, :kp]]
            P = np.stack([(labs == b).mean(1) for b in range(self.D)], 1)    # benchmark posterior
            bsk.append((self.Y[nn[:, :k]].sum(1) + self.tau * k * (P @ self.A)) / ((1 + self.tau) * k))
        out = {'bsk': np.concatenate(bsk)}
        if self.w_lr > 0 and self.glob == 'krr':
            out['lr'] = torch.cat([torch.exp((Q[i:i + 2048].double() @ self.E.double().T - 1) / self.h) @ self.alpha
                                   for i in range(0, len(Q), 2048)]).add(self.mu).cpu().numpy()
        elif self.w_lr > 0:
            with torch.no_grad(): out['lr'] = torch.sigmoid(Q @ self.W * 10 + self.b).double().cpu().numpy()
        return out

    def score(self, q):
        c = self.components(q)
        s = (1 - self.w_lr) * c['bsk'] + (self.w_lr * c['lr'] if self.w_lr > 0 else 0)
        return s + 1e-6 * self.prior
