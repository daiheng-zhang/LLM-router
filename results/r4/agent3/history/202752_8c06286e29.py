import numpy as np, os
from skr import Router as SKR
from prev_agent import Router as DCR
W = float(os.environ.get('COMBO_W', 0.5))
class Router:
    def fit(self, tr, ctx):
        self.a = SKR(); self.a.fit(tr, ctx); self.b = DCR(); self.b.fit(tr, ctx)
    def score(self, q):
        return (1 - W) * self.a.score(q) / 1.5 + W * self.b.score(q)
