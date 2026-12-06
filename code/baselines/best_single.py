import numpy as np
class Router:
    def fit(self, train, ctx):
        ds = np.array(train.dataset)
        self.acc = np.mean([train.Y[ds == d].mean(0) for d in sorted(set(ds))], axis=0)
    def score(self, q):
        return np.tile(self.acc, (len(q), 1))
