"""Block sufficient statistics for any pair of linear projections on six sensors."""
from dataclasses import dataclass,fields
import numpy as np
from inverse_projection import Design
from stream_input import STEP,stieger,forenzo,split

def moments(x,n,cmd,start):
    """Past-only full second moments in H,V,P order. Rows correspond to scored trials."""
    d=x.shape[1]
    prompts=np.repeat(cmd,n)
    assert x.shape==(n.sum(),d)
    end=np.cumsum(n)[start-1:-1]
    def calc(mask,cap):
        a=x[mask]
        idx=np.r_[0,mask.cumsum()][end]
        span=np.minimum(idx,cap)
        assert span.min()>0
        def mean(v):
            cs=np.concatenate([np.zeros_like(v[:1]),v.cumsum(axis=0)])
            return (cs[idx]-cs[idx-span])/span[:,None]
        return mean(a),mean((a[:,:,None]*a[:,None,:]).reshape(len(a),-1)).reshape(-1,d,d)
    means=[];seconds=[]
    for signs in [(1,2),(3,4)]:
        p,q=[calc(prompts==k,750) for k in signs]
        means.append((p[0]+q[0])/2);seconds.append((p[1]+q[1])/2)
    m,c=calc(np.ones(len(x),bool),1500)
    means.append(m);seconds.append(c)
    return np.stack(means,axis=1),np.stack(seconds,axis=1)

@dataclass
class Sufficient:
    total: np.ndarray
    mean: np.ndarray
    second: np.ndarray
    n: np.ndarray
    cmd: np.ndarray
    actual: np.ndarray
    block: np.ndarray
    person: np.ndarray
    run: np.ndarray
    def subset(self,mask):
        return Sufficient(*(getattr(self,k.name)[mask] for k in fields(self)))
    @classmethod
    def concatenate(cls,parts):
        return cls(*(np.concatenate([getattr(a,k.name) for a in parts]) for k in fields(cls)))
    def design(self,mode,mean_only=False):
        def select(z):
            if mode=='own':return z[:,:2]
            if mode=='F':a=z[:,:2].mean(1)
            else:
                a=z[:,{'H':0,'V':1,'P':2,'frozen_H':3,'frozen_P':4}[mode]]
            return np.repeat(a[:,None],2,axis=1)
        shift=select(self.mean)
        cov=select(self.second)-shift[:,:,:,None]*shift[:,:,None,:]
        g=self.total[:,None,:]-self.n[:,None,None]*shift
        return Design(g/self.n[:,None,None] if mean_only else g,cov,self.block,self.n<151)

def process(job):
    block,item=job
    tag,a,y,u,n,start=item
    assert len(n)==start+50 and a.shape[-1]==6
    x=[z[STEP:STEP+k] for z,k in zip(a,n)]
    total=np.array([v.sum(0) for v in x[start:]])
    mu,q=moments(np.concatenate(x),n,y,start)
    def freeze(z):
        return np.concatenate([z,np.broadcast_to(z[:1,[0,2]],(len(z),2,*z.shape[2:]))],axis=1)
    ds='Stieger' if tag['dataset']!='Forenzo' else 'Forenzo'
    return (ds,tag['task']),Sufficient(total,freeze(mu),freeze(q),n[start:],y[start:],u[start:],
                     np.full(50,block),np.full(50,tag['person']),np.repeat([2,3],25))

def sources(base):
    yield from stieger(base,range(1,63),range(1,5),True)
    yield from forenzo(base)

def conventional(tag,people):
    ds,task=tag
    return split() if ds=='Stieger' else (sorted(set(people[people%2==1])),sorted(set(people[people%2==0])))
