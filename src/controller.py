"""EEG component mappings and completed-trial buffers. Requires only NumPy."""
import numpy as np

# Independent linear contrast matrices in C3 C4 P3 P4 PZ POZ order.
X_M=[-1,1,0,0,0,0]; Y_M=[-1,-1,0,0,0,0]
X_O=[0,0,1,-1,0,0]; Y_O=[0,0,0,0,-1,-1]
Y_C=[-1,-1,0,0,-1,-1]
MAPS={'MI':(X_M,Y_M),'OSA':(X_O,Y_O),'MIOSA1':(X_M,Y_O),'MIOSA2':(X_O,Y_M),
      'MIOSA':([-1,1,-1,1,0,0],Y_C),'sum':([-1,1,1,-1,0,0],Y_C)}

class Replay:
    def __init__(self,dimension):
        assert dimension in (1,2)
        self.dim=dimension
        self.memory={k:np.empty((0,dimension)) for k in range(1,dimension*2+1)}
        self.pooled=np.empty((0,dimension))
        self.initial=None
    def observe(self,completed_command,x):
        assert completed_command in self.memory and len(x)>0
        assert x.shape[1]==self.dim and np.all(np.isfinite(x))
        self.memory[completed_command]=np.concatenate([self.memory[completed_command],x])[-750:].copy()
        self.pooled=np.concatenate([self.pooled,x])[-1500:].copy()
    def references(self):
        def moments(z):
            return np.stack([z.mean(0),(z*z).mean(0)])
        if not all(len(t) for t in self.memory.values()):return {}
        m=np.array([moments(z) for z in self.memory.values()])
        h=m[:2].mean(0);p=moments(self.pooled)
        if self.initial is None:self.initial=h.copy(),p.copy()
        out={'H':h,'P':p,'frozen_H':self.initial[0],'frozen_P':self.initial[1]}
        if self.dim==2:
            v=m[2:].mean(0)
            out.update(own=np.column_stack([h[:,0],v[:,1]]),V=v,F=m.mean(0))
        return out
    def predict(self,x):
        # No future length enters a prefix. Mean or sum has identical direction.
        assert x.ndim==2 and x.shape[1]==self.dim
        y=x.mean(0)
        out={}
        for k,m in self.references().items():
            sd=np.sqrt(m[1]-m[0]**2)
            if np.all(np.isfinite(sd)&(sd>0)):
                z=(y-m[0])/sd
                score=np.stack([z,-z],axis=1).ravel()
                idx=(score==score.max())
                out[k]=idx/idx.sum()
        return out

