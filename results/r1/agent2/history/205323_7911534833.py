"""Rare-gated expected-utility router (RGEU).

score_m(x) = P_hat(m correct | x) + lam * pi_hat(x) * R_hat_m(x)

  P_hat      : KNN (k_p=80) local accuracy of model m                    -> overall accuracy term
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


class Router:
    def __init__(self, k_p=80, k_r=640, k_d=40, a=20.0, b=20.0, lam=16.0, rare_max=None, gate_thr=0.95):
        self.k_p, self.k_r, self.k_d, self.a, self.b, self.lam = k_p, k_r, k_d, a, b, lam
        self.rare_max = rare_max
        self.gate_thr = gate_thr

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
        self.prior = C.mean(0)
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
        P = self.C[ip].mean(1)
        pi = self.R[ip].mean(1)
        Pd = np.stack([(self.dsi[idd] == g).mean(1) for g in range(self.G)], 1)
        prior = Pd @ self.Rd
        Rx = (self.CR[ir].sum(1) + self.a * prior) / (self.R[ir].sum(1)[:, None] + self.a)
        self._purity = Pd.max(1)
        return P, pi, Rx

    def score(self, q):
        P, pi, Rx = self.components(q)
        # benchmark-recognition gate: only use the rare-expert term where the neighbourhood is
        # (almost) pure in one training benchmark, i.e. the rare-expert profile is about this task.
        gate = (self._purity >= self.gate_thr).astype(np.float32)
        return P + self.lam * (gate * pi)[:, None] * Rx + 1e-4 * self.prior
