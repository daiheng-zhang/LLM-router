"""Rare-gated expected-utility router (RGEU).

score_m(x) = P_hat(m correct | x) + (lam / P_train(rare)) * gate(x) * pi_hat(x) * R_hat_m(x),  lam=2

  P_hat      : accuracy of model m in x's cluster, averaged over 6 k-means partitions (K=32/64/128 x 2 seeds)
               (falls back to 80-NN accuracy if Ks=())          -> overall accuracy term
  pi_hat(x)  : KNN (k_p=80) local fraction of "rare" queries (1..3 of M models correct)
  R_hat_m(x) : P(m correct | query is rare, x), estimated from the rare neighbours among a WIDE
               neighbourhood (k_r=640) and shrunk (Beta/Dirichlet-style, strength a) toward a
               benchmark-level rare-expert profile (benchmark mixture from a k_d=40 neighbour vote),
               itself shrunk (strength b) toward the global rare-expert profile.

The second term is the expected contribution of routing to m to the rare-recall part of the objective
(P(m correct AND rare | x) = pi * R), so the rule is a plug-in Bayes decision for J = acc + 0.5 rare@1.
Benchmark-recognition gate: the rare term is applied only when >= 95% of the k_d nearest
neighbours come from one training benchmark (otherwise the rare-expert profile is borrowed from a
different task and hurts; see NOTES.md, leave-one-benchmark-out).
Rare events are sparse, so R is estimated with multi-scale pooling + hierarchical shrinkage.
Pool-agnostic: no model/benchmark identities are used; "rare" = 1..3 correct models (as in the metric).
"""
import numpy as np


# cw, a_p, soft_beta: ablation knobs, all OFF by default (see NOTES.md)
class Router:
    def __init__(self, k_p=80, k_r=640, k_d=40, a=20.0, b=20.0, lam=2.0, rare_max=None, gate_thr=0.95, cw=0.0, a_p=0.0, soft_beta=None,
                 Ks=(32, 64, 128), km_seeds=2):
        self.k_p, self.k_r, self.k_d, self.a, self.b, self.lam = k_p, k_r, k_d, a, b, lam
        self.rare_max = rare_max
        self.gate_thr = gate_thr
        self.cw = cw
        self.a_p = a_p
        self.soft_beta = soft_beta
        self.Ks, self.km_seeds = Ks, km_seeds

    def fit(self, train, ctx):
        self.device = ctx.get('device', 'cpu')
        try:
            import torch
            torch.set_num_threads(int(ctx.get('n_threads', 16)))
            self.torch = torch
        except Exception:
            self.torch = None
        self.E = train.emb.astype(np.float32)
        C = (train.Y > 0.5).astype(np.float32)
        M = C.shape[1]
        rmax = self.rare_max if self.rare_max is not None else 3
        nc = C.sum(1)
        R = ((nc >= 1) & (nc <= rmax)).astype(np.float32)
        self.C, self.R = C, R
        self.CR = C * R[:, None]                     # model correct AND query rare
        ds = np.array(train.dataset) if train.dataset is not None else np.zeros(len(C), dtype=object)
        names = sorted(set(ds))
        self.dsi = np.array([names.index(x) for x in ds])
        G = len(names)
        glob = self.CR.sum(0) / max(R.sum(), 1.0)
        Rd = np.zeros((G, M), np.float32)
        for g in range(G):
            s = self.dsi == g
            Rd[g] = (self.CR[s].sum(0) + self.b * glob) / (R[s].sum() + self.b)
        self.Rd, self.G = Rd, G
        self.Ad = np.stack([C[self.dsi == g].mean(0) for g in range(G)])   # benchmark-level accuracy
        self.prior = C.mean(0)
        # objective-derived scaling: rare@1 averages over rare queries only, so the per-query value of
        # a rare hit is inversely proportional to the rare rate -> lam_eff = lam / P(rare).
        self.lam_eff = self.lam / max(R.mean(), 1e-3)
        # optional neighbour weight for R: queries with fewer correct models identify the expert more sharply
        self.wR = R * np.where(nc > 0, 1.0 / np.maximum(nc, 1), 0) ** self.cw
        if self.soft_beta is not None:   # soft rarity: also learn from near-rare queries (4,5,.. correct)
            self.wR = (nc >= 1) * np.exp(-self.soft_beta * np.maximum(nc - rmax, 0))
        self.CRw = C * self.wR[:, None]
        # accuracy term: ensemble of k-means partitions (multi-scale K, several seeds) -> cluster-mean accuracy
        self.cents, self.ctabs = [], []
        if self.Ks:
            from sklearn.cluster import KMeans
            seed = int(ctx.get('seed', 0))
            for K in self.Ks:
                K = min(K, max(2, len(C) // 20))
                for s_ in range(self.km_seeds):
                    km = KMeans(K, n_init=3, random_state=seed * 100 + s_).fit(self.E)
                    lab = km.labels_
                    tab = np.stack([C[lab == j].mean(0) if (lab == j).any() else C.mean(0) for j in range(K)])
                    self.cents.append(km.cluster_centers_.astype(np.float32)); self.ctabs.append(tab.astype(np.float32))
        if self.torch is not None:
            self.Et = self.torch.tensor(self.E, device=self.device)

    def _neighbours(self, Q, k):
        k = min(k, self.E.shape[0])
        if self.torch is not None:
            t = self.torch
            out = []
            for s in range(0, len(Q), 2048):
                q = t.tensor(Q[s:s + 2048].astype(np.float32), device=self.device)
                _, i = (q @ self.Et.T).topk(k, dim=1)
                out.append(i.cpu().numpy())
            return np.concatenate(out)
        sims = Q @ self.E.T
        i = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        o = np.argsort(-np.take_along_axis(sims, i, 1), axis=1, kind='stable')
        return np.take_along_axis(i, o, 1)

    def components(self, q):
        kmax = max(self.k_p, self.k_r, self.k_d)
        nn = self._neighbours(q.emb, kmax)
        ip, ir, idd = nn[:, :self.k_p], nn[:, :self.k_r], nn[:, :self.k_d]
        Pd = np.stack([(self.dsi[idd] == g).mean(1) for g in range(self.G)], 1)
        P = (self.C[ip].sum(1) + self.a_p * (Pd @ self.Ad)) / (ip.shape[1] + self.a_p)
        pi = self.R[ip].mean(1)
        prior = Pd @ self.Rd
        Rx = (self.CRw[ir].sum(1) + self.a * prior) / (self.wR[ir].sum(1)[:, None] + self.a)
        self._purity = Pd.max(1)
        return P, pi, Rx

    def score(self, q):
        P, pi, Rx = self.components(q)
        if self.cents:
            Qe = q.emb.astype(np.float32)
            Pc = []
            for cen, tab in zip(self.cents, self.ctabs):
                d = (Qe ** 2).sum(1)[:, None] - 2 * Qe @ cen.T + (cen ** 2).sum(1)[None]
                Pc.append(tab[np.argmin(d, 1)])
            P = np.mean(Pc, 0)
        # benchmark-recognition gate: only use the rare-expert term where the neighbourhood is
        # (almost) pure in one training benchmark, i.e. the rare-expert profile is about this task.
        gate = (self._purity >= self.gate_thr).astype(np.float32)
        return P + self.lam_eff * (gate * pi)[:, None] * Rx + 1e-4 * self.prior
