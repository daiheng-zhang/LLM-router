import numpy as np
class Router:
    def fit(self, train, ctx):
        self.M = train.Y.shape[1]; self.rng = np.random.RandomState(ctx['seed'])
    def score(self, q):
        return self.rng.rand(len(q), self.M)
