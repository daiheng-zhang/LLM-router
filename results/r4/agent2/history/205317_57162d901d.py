import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'submission'))
from router_v2 import Router as _R
class Router(_R):
    def __init__(self): super().__init__(n_nca=4, w=(0.25, 0.25, 0.5))
