import sys; sys.path.insert(0, '/work/submission')
import numpy as np, router as _r
class Router(_r.Router):
    """ablation: benchmark posterior x per-benchmark accuracy only (no difficulty)"""
    def fit(self, tr, ctx):
        super().fit(tr, ctx); names, inv = np.unique(np.array(tr.dataset), return_inverse=True)
        self.mu = np.stack([self.Y[inv == j].mean(0) for j in range(len(names))])
    def score(self, q):
        return self.clf.predict_proba(self.v.transform(q.prompt)) @ self.mu
