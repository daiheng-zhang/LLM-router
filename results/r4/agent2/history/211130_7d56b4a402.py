import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'submission'))
from router import Router as _R
class Router(_R):
    def __init__(self): super().__init__(n_ens=0, w=(0.5, 0.0, 0.5))
