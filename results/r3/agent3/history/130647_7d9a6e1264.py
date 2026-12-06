import sys; sys.path.insert(0, '/work/submission')
import router as _r
class Router(_r.Router):
    """simpler variant: h-only DCR (k=80) + 0.5 cluster32"""
    def __init__(self): super().__init__(configs=((80, 20, 0, 0),))
