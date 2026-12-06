import sys; sys.path.insert(0, '/work/submission')
import router as _r
class Router(_r.Router):
    """stress test: same router, k-means / torch seed = 2"""
    def fit(self, tr, ctx): return super().fit(tr, dict(ctx, seed=2))
