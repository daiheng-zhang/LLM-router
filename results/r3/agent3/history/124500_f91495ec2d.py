import sys; sys.path.insert(0, '/work/submission')
import router as _r
class Router(_r.Router):
    def __init__(self): super().__init__(configs=((80,20,1,0),))
