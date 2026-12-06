import sys; sys.path.insert(0, '/work/submission')
import numpy as np, router as _r
from sklearn.linear_model import LogisticRegression
class Router(_r.Router):
    """ablation: benchmark posterior from the embedding (LR, C=10) instead of prompt TF-IDF"""
    def fit(self, tr, ctx):
        super().fit(tr, ctx); names, inv = np.unique(np.array(tr.dataset), return_inverse=True)
        self.clf2 = LogisticRegression(C=10, max_iter=500).fit(tr.emb, inv)
        self.clf = self; self.v = self
    def transform(self, prompts): return self._q.emb
    def predict_proba(self, X): return self.clf2.predict_proba(X)
    def score(self, q):
        self._q = q; return super().score(q)
