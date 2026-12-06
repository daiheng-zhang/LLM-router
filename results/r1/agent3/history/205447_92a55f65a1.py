import sys; sys.path.insert(0,'/work/submission')
from router import Router as R0
class Router(R0):
    def __init__(self): super().__init__(use_mlp=False, lam=1.0, s0_q=70)
