import numpy as np
from sklearn.cluster import KMeans
class Router:
    def __init__(self, K=32): self.K=K
    def fit(self, tr, ctx):
        C=(tr.Y>0.5).astype(np.float32); self.prior=C.mean(0)
        km=KMeans(self.K,n_init=3,random_state=ctx.get('seed',0)).fit(tr.emb); lab=km.labels_
        self.cen=km.cluster_centers_.astype(np.float32)
        self.acc=np.stack([(C[lab==c].sum(0)+5*self.prior)/((lab==c).sum()+5) for c in range(self.K)])
    def score(self, q): return self.acc[np.argmax(q.emb@self.cen.T,1)]+1e-4*self.prior
