import numpy as np
from sklearn.cluster import KMeans
class Router:
    """baseline cluster32 with k-means seed 3 (for paired comparison)"""
    def fit(self, train, ctx):
        self.km = KMeans(32, n_init=4, random_state=3).fit(train.emb)
        lab = self.km.labels_; self.prior = train.Y.mean(0)
        self.acc = np.stack([train.Y[lab == c].mean(0) if (lab == c).any() else self.prior for c in range(32)])
    def score(self, q):
        return self.acc[self.km.predict(q.emb.astype(self.km.cluster_centers_.dtype))] + 1e-4 * self.prior
