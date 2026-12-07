"""Starting point: k-means cluster router (Avengers-style), the strongest of the simple baselines.

Cluster the training embeddings; a query is routed by the per-model accuracy of its nearest cluster.
"""
import numpy as np
from sklearn.cluster import KMeans


class Router:
    def __init__(self, K=64):
        self.K = K

    def fit(self, train, ctx):
        self.km = KMeans(self.K, n_init=4, random_state=ctx['seed']).fit(train.emb)
        lab = self.km.labels_; self.prior = train.Y.mean(0)
        self.acc = np.stack([train.Y[lab == c].mean(0) if (lab == c).any() else self.prior for c in range(self.K)])

    def score(self, q):
        return self.acc[self.km.predict(q.emb.astype(self.km.cluster_centers_.dtype))] + 1e-4 * self.prior
