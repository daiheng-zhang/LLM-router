import numpy as np
def topk(sims,k):
    nn=np.argpartition(-sims,k-1,axis=1)[:,:k]; return nn, np.take_along_axis(sims,nn,1)
class Router:
    def __init__(self, k=80, kd=50, k2=300, lam=8.0, alpha=1000.0, beta=0.0, kr=None, cheat=False, rlo=1, rhi=3):
        self.__dict__.update(locals()); del self.__dict__['self']
    def fit(self, tr, ctx):
        self.E=tr.emb.astype(np.float32); C=(tr.Y>0.5).astype(np.float32); n=C.sum(1)
        self.C=C; self.r=((n>=self.rlo)&(n<=self.rhi)).astype(np.float32)
        ds=np.array(tr.dataset); self.names,self.inv=np.unique(ds,return_inverse=True); D=len(self.names)
        self.D1=np.eye(D,dtype=np.float32)[self.inv]
        self.Pd=np.stack([C[self.inv==d].mean(0) for d in range(D)])          # P(y_m|d)
        self.Pdr=np.stack([(C[(self.inv==d)&(self.r>0)].sum(0)+C[self.inv==d].mean(0)*2)/( ((self.inv==d)&(self.r>0)).sum()+2) for d in range(D)])  # P(y_m|rare,d)
        self.prior=C.mean(0)
    def score(self, q):
        sims=q.emb@self.E.T
        nn,s=topk(sims,max(self.k,self.kd,self.k2, self.kr or 0))
        o=np.argsort(-s,1); nn=np.take_along_axis(nn,o,1)
        pd=self.D1[nn[:,:self.kd]].mean(1)                     # soft benchmark posterior
        Cn=self.C[nn[:,:self.k]]
        p=(Cn.sum(1)+self.beta*(pd@self.Pd))/(self.k+self.beta)
        kr=self.kr or self.k
        prare=self.r[nn[:,:kr]].mean(1)
        R2=self.r[nn[:,:self.k2]]; Cr=(self.C[nn[:,:self.k2]]*R2[:,:,None]).sum(1)
        pr=(Cr+self.alpha*(pd@self.Pdr))/(R2.sum(1)[:,None]+self.alpha)
        return p+self.lam*prare[:,None]*pr+1e-4*self.prior
