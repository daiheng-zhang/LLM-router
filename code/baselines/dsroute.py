"""Predicted-benchmark router: classify the benchmark from the embedding, then rank models by their training
accuracy on that benchmark (soft: P(benchmark | x) @ per-benchmark accuracy). A learnable stand-in for the Dataset Oracle."""
import os, numpy as np
from sklearn.linear_model import LogisticRegression
class Router:
    def __init__(self):
        self.C = float(os.environ.get('DS_C', 10.0))
    def fit(self, train, ctx):
        names, inv = np.unique(np.array(train.dataset), return_inverse=True)
        self.clf = LogisticRegression(C=self.C, max_iter=300).fit(train.emb, inv)
        self.acc = np.stack([train.Y[inv == j].mean(0) for j in range(len(names))]); self.prior = train.Y.mean(0)
    def score(self, q):
        return self.clf.predict_proba(q.emb) @ self.acc + 1e-4 * self.prior
