"""Rolling covariance of the shared montage, using no later trial or response."""
import numpy as np
from inverse_data import Sufficient
MODES=('H','V','own','F','P','frozen_H','frozen_P')

def fill(block,run,totals,means,seconds):
    d=totals.shape[-1]
    tail=[np.empty((0,d)) for _ in range(5)]
    u=np.zeros((5,d));v=np.zeros((5,d,d))
    warm=np.flatnonzero(block.run==2)[0]
    start=np.flatnonzero(block.run==run)[0]
    assert start>=warm and np.all(block.run[start:start+25]==run)
    for t in range(start+25):
        x=np.asarray(block.steps[t],float)
        if t==warm:
            assert all(len(a) for a in tail)
            for dst,a in ((means,u),(seconds,v)):
                dst[:,3]=(a[0]+a[1])/2
                dst[:,4]=a[4]
        if t>=start:
            i=t-start
            totals[i]=x.sum(0)
            for dst,a in ((means,u),(seconds,v)):
                dst[i,0]=(a[0]+a[1])/2
                dst[i,1]=(a[2]+a[3])/2
                dst[i,2]=a[4]
        for j,cap in [(int(block.command[t])-1,750),(4,1500)]:
            z=np.concatenate((tail[j],x),axis=0)[-cap:]
            tail[j]=z.copy()
            u[j]=z.mean(0)
            v[j]=(z.T@z)/len(z)

def assemble(blocks,run):
    n=len(blocks)*25;d=blocks[0].steps[0].shape[1]
    ids=np.repeat(np.arange(len(blocks)),25)
    total=np.empty((n,d));mean=np.empty((n,5,d));second=np.empty((n,5,d,d))
    for i,b in enumerate(blocks):
        sl=slice(i*25,(i+1)*25)
        fill(b,run,total[sl],mean[sl],second[sl])
    def extract(name):
        return np.concatenate([getattr(b,name)[b.run==run] for b in blocks])
    return Sufficient(total,mean,second,extract('n'),extract('command'),extract('actual'),ids,
                       np.repeat([b.person for b in blocks],25),np.full(n,run))
