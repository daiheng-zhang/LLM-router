"""Rare-aware multi-scale KNN router ("hardness-conditional profile" router).

score_m(x) = p_m(x) + lam * rho(x) * q_m(x)

  p_m(x)  = mean_{i in N_k(x)} y_im                     local accuracy of model m (k=80)
  rho(x)  = mean_{i in N_k(x)} 1[i is rare]             local rate of rare queries (1-3 solvers)
  q_m(x)  = P(y_m = 1 | rare, x), estimated at the *benchmark* scale:
            sum_d pi_d(x) * P(y_m=1 | rare, d), with pi(x) = benchmark vote of the kd nearest
            neighbours, lightly mixed with the local rare-neighbour counts (Bayesian shrinkage, alpha).
            When the benchmark posterior is uncertain (1 - max pi large) the benchmark profile is shrunk
            toward the pool-wide rare profile (g = adapt * (1 - max pi)): an unrecognised task should not
            inherit a neighbouring benchmark's rare specialist. Second uncertainty signal (novelty): if the
            query's mean top-10 similarity is lower than the typical (median, leave-one-out) top-10
            similarity of its voted benchmark's own queries, g rises to (t_d - s10)/tau (tau=0.2).
  p is multiplied by w(x) = sum_d pi_d(x) * N/(D*n_d): avg_acc is a macro average over benchmarks,
  so a hit on a small benchmark is worth more (exact objective weighting; matters for unbalanced pools).
  lam     = kappa * 0.5 * N / N_rare                    the weight the objective gives a rare hit
                                                         relative to an average-accuracy hit

i.e. a plug-in Bayes decision for E[avg-acc gain + 0.5*rare-recall gain], where the sparse,
noisy rare-conditional term is estimated at a coarser scale than the dense accuracy term.
Pool-agnostic: uses only Y and (in fit) the benchmark label as a grouping signal.
"""
import numpy as np


class Router:
    def __init__(self, k=80, kd=50, k2=300, kappa=2.0, alpha=1000.0, rlo=1, rhi=3, uncond=False, gam=0.0, adapt=1.0, nov=1.0, tau=0.2, dsw=1.0, pc=2.0):
        self.dsw, self.pc = dsw, pc
        self.nov, self.tau = nov, tau
        self.adapt=adapt
        self.k, self.kd, self.k2, self.kappa, self.alpha = k, kd, k2, kappa, alpha
        self.rlo, self.rhi, self.uncond, self.gam = rlo, rhi, uncond, gam

    def fit(self, tr, ctx):
        self.E = tr.emb.astype(np.float32)
        C = (tr.Y > 0.5).astype(np.float32); n = C.sum(1)
        self.C = C
        self.r = ((n >= self.rlo) & (n <= self.rhi)).astype(np.float32)
        ds = np.array(tr.dataset)
        names, inv = np.unique(ds, return_inverse=True); D = len(names)
        self.D1 = np.eye(D, dtype=np.float32)[inv]
        Pd = np.stack([C[inv == d].mean(0) for d in range(D)])                       # P(y_m | d)
        nr = np.array([((inv == d) & (self.r > 0)).sum() for d in range(D)], np.float32)
        Sr = np.stack([C[(inv == d) & (self.r > 0)].sum(0) for d in range(D)])
        self.Pdr = Pd.copy() if self.uncond else (Sr + self.pc * Pd) / (nr[:, None] + self.pc)   # P(y_m | rare, d), shrunk to P(y_m|d)
        self.Pgr = (C * self.r[:, None]).sum(0) / max(1.0, self.r.sum())             # pool-wide rare profile
        self.lam = self.kappa * 0.5 * len(n) / max(1.0, self.r.sum())
        self.prior = C.mean(0)
        self.wd = (len(n) / (D * np.bincount(inv, minlength=D))).astype(np.float32)   # macro-average weight per benchmark
        if self.nov > 0:   # typical top-10 (leave-one-out) similarity of a benchmark's queries to the training set
            S = self.E @ self.E.T; np.fill_diagonal(S, -9)
            t10 = -np.partition(-S, 10, axis=1)[:, :10].mean(1)
            self.td = np.array([np.median(t10[inv == d]) for d in range(D)], np.float32)

    def score(self, q):
        sims = q.emb.astype(np.float32) @ self.E.T
        K = min(max(self.k, self.kd, self.k2), sims.shape[1])
        nn = np.argpartition(-sims, K - 1, axis=1)[:, :K]
        s = np.take_along_axis(sims, nn, 1)
        nn = np.take_along_axis(nn, np.argsort(-s, 1, kind='stable'), 1)              # sorted by similarity
        pd = self.D1[nn[:, :self.kd]].mean(1)                                          # soft benchmark posterior
        p = self.C[nn[:, :self.k]].mean(1)                                             # local accuracy
        rho = self.r[nn[:, :self.k]].mean(1)                                           # local rarity
        R2 = self.r[nn[:, :self.k2]]
        Cr = (self.C[nn[:, :self.k2]] * R2[:, :, None]).sum(1)
        g = np.clip(self.gam + self.adapt * (1 - pd.max(1, keepdims=True)), 0, 1)
        if self.nov > 0:
            s10 = np.take_along_axis(sims, nn[:, :10], 1).mean(1)
            z = np.clip((pd @ self.td - s10) / self.tau, 0, 1)[:, None]          # novelty vs the voted benchmark
            g = np.maximum(g, self.nov * z)
        prof = (1 - g) * (pd @ self.Pdr) + g * self.Pgr
        qm = (Cr + self.alpha * prof) / (R2.sum(1)[:, None] + self.alpha)              # rare-conditional profile
        if self.dsw > 0: p = p * (pd @ self.wd)[:, None] ** self.dsw
        return p + self.lam * rho[:, None] * qm + 1e-4 * self.prior
