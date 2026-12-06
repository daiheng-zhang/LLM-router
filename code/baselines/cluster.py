"""Avengers-style cluster router: k-means on embeddings, per-cluster model accuracy."""
import os, numpy as np
from sklearn.cluster import KMeans
class Router:
    def __init__(self):
        self.K = int(os.environ.get('CL_K', 64))
    def fit(self, train, ctx):
        self.km = KMeans(self.K, n_init=4, random_state=ctx['seed']).fit(train.emb)
        lab = self.km.labels_; M = train.Y.shape[1]; self.prior = train.Y.mean(0)
        self.acc = np.stack([train.Y[lab == c].mean(0) if (lab == c).any() else self.prior for c in range(self.K)])
    def score(self, q):
        return self.acc[self.km.predict(q.emb.astype(self.km.cluster_centers_.dtype))] + 1e-4 * self.prior
