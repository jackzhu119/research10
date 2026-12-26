"""Frozen unlabelled TU pipeline, separate physical alignment, filters and test forecasts."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy.linalg as la
from scipy.special import softmax,logsumexp
from tu_panels import training,safe_indices,online,folders,ITEMS
from choice_support import centered
from support_fit import oracle
from panel_windows import SITES

@dataclass
class Block:
    x:np.ndarray
    ids:tuple
    scale:float
    live:np.ndarray
    pairs:np.ndarray
    triples:np.ndarray
    power:np.ndarray
    pooled:np.ndarray
    samples:int
    min_ms:float

def block(p,width,hz):
    X=centered(p.X[0])
    scale=np.sqrt(np.mean(X[:,:,0]**2))
    if scale<=0 or not np.isfinite(scale):raise ValueError('scale')
    x=X/scale
    n,k,r,d=x.shape
    live,ix,jx,gap=safe_indices(p.positions[0],width)
    m=np.zeros((r,r));m[ix[:,0],ix[:,1]]=1/(2*len(ix))
    m+=m.T.copy()
    v=x.reshape(-1,r,d)
    g=(v.transpose(0,2,1)@(m@v)).sum(0)/n
    z=x[:,:,live].reshape(-1,d)
    return Block(x,p.rows,scale,live,ix,jx,.5*(g+g.T),z.T@z,len(z),gap*1000/hz)
def moment(q,w):
    z=(q.x@w).reshape(-1,len(q.x[0,0]))
    i=q.triples
    a=(z[:,i[:,0]]*z[:,i[:,1]]*z[:,i[:,2]]).mean()
    b=(z[:,q.live].mean(1)**3).mean()
    return a,b
def combine(P,R,n):
    c=oracle(R/n,n)
    lam,v=la.eigh(P,c)
    return v[:,-1],c,lam[-2:]
def crossfit(ds):
    """Equivalent to refitting after dropping each orientation donor.
    Subtractions are on other-donor sufficient statistics only.
    """
    if len(ds)<2:raise ValueError('need at least two donors')
    p=sum(d.power for d in ds);n=sum(d.samples for d in ds);r=sum(d.pooled for d in ds)
    a,C,v=combine(p/len(ds),r,n)
    q=np.array([moment(d,a)for d in ds])
    same=a*np.sign(q[:,0].sum())
    A=[];B=[];weights=[]
    for d in ds:
        w=combine((p-d.power)/(len(ds)-1),r-d.pooled,n-d.samples)[0]
        m,s=moment(d,w)
        A.append(m*w);B.append(s*w);weights.append(m)
    share=np.max(np.abs(weights))/np.sum(np.abs(weights))
    return dict(cross=np.mean(A,axis=0),raw=np.mean(B,axis=0),same=same),C,a,dict(
        eigen=v[-1],second=v[0],max_weight=share,donors=len(ds))

def latent(ds,C,v,profile,maxiter=200):
    """Profile donor-item-repetition effects with different panel sizes."""
    X=np.concatenate([a.x[:,:,a.live].sum(2)for a in ds])
    R=np.array([len(a.live)for a in ds])
    t=np.array([len(a.ids)for a in ds]);k=X.shape[1]
    start=np.r_[0,t.cumsum()[:-1]]
    idx=np.repeat(np.arange(len(ds)),t)
    F=la.cho_factor(C)
    def run(w):
        P=np.full((len(ds),k),1./k)
        r0=-np.inf;complete=False
        for it in range(maxiter+1):
            delta=P-1/k
            e=(w@C@w)*R
            u=(X@w)+(delta*e[:,None])[idx]
            val=np.mean(logsumexp(u,axis=1)-np.log(k)-.5*(e*(1-1/k+(delta**2).sum(1)))[idx])
            if not np.isfinite(val) or val<r0-1.e-8:raise ArithmeticError('likelihood')
            complete=val-r0<=1.e-10*(1+abs(val))
            if complete or it==maxiter:break
            r0=val
            q=softmax(u,axis=1)
            if profile:P=np.add.reduceat(q,start,axis=0)/t[:,None]
            den=np.sum(t*R*(1-(P**2).sum(1)))
            if den<=0:raise ArithmeticError('unidentified')
            h=np.einsum('jk,jkp->p',q,X)/den
            w=la.cho_solve(F,h)
        return w,val,it,complete
    a,b=run(v),run(-v)
    result=a if a[1]>=b[1]else b
    return result[0],dict(likelihood=result[1],converged=result[3],iterations=result[2],
         gap=abs(a[1]-b[1]),other_stopped=not(a[3]and b[3]))
def fixed(n):
    a=np.zeros((7,n));a[2:5,[SITES.index(t)for t in ('P3','Pz','P4')]]=1/9
    return a.ravel()
def decision(x,w):
    q=x@w
    s=q-q.mean(1,keepdims=True)
    scale=np.linalg.norm(s,axis=1,keepdims=True)
    z=np.divide(s,scale,out=np.zeros_like(s),where=scale>0)
    win=z>=z.max(1,keepdims=True)-1.e-12
    return win/win.sum(1,keepdims=True),z
def forecasts(W,x,b):
    out={}
    for key,w in W.items():
        post=x if key!='batch'else centered(x)
        a,s=decision(b if key=='pre'else post,w)
        out[key]=a;out['val_'+key]=s
    return out
def available(src,n):
    donors={};notes=[]
    for i,path in enumerate(src):
        try:
            p,span,hz,total=training(path,n)
            d=block(p,span,hz)
            donors[i]=d
            notes.append(dict(index=i,available=True,total=total,used=len(p.rows),scale=d.scale,
                live=len(d.live),pairs=len(d.pairs),triples=len(d.triples),min_ms=d.min_ms))
        except ValueError as e:
            if not str(e).startswith(('no separated triple','too few scale-disjoint repeats','no physical calibration panel')):raise
            notes.append(dict(index=i,available=False,reason=str(e)))
    return donors,pd.DataFrame(notes)
def run(base,tag,n):
    d=base/f's295fits-{tag}'/str(n);d.mkdir(exist_ok=True,parents=True)
    src=folders(base,tag)
    donors,q=available(src,n)
    q.to_csv(d/'availability.csv',index=False)
    print(tag,n,'eligible donors',len(donors),'of',len(src),flush=True)
    if len(donors)<3:raise ValueError('insufficient support for cohort-level fit')
    logs=[];em=[]
    for i,path in enumerate(src):
        bank=[v for j,v in donors.items() if i!=j]
        W,C,initial,a=crossfit(bank)
        logs.append(dict(index=i,**a))
        if n==8:
            W.update(fixed=fixed(n),batch=W['cross'],negative=-W['cross'],pre=W['cross'])
            for model,profile in [('em',False),('em_profile',True)]:
                W[model],z=latent(bank,C,initial,profile)
                em.append(dict(index=i,model=model,**z))
        keys,x,b=online(path,n)
        pred=forecasts(W,x,b)
        np.savez_compressed(d/f'blind-{i:02}.npz',**W,covariance=C)
        np.savez_compressed(d/f'scores-{i:02}.npz',trials=keys,**pred)
    pd.DataFrame(logs).to_csv(d/'lines.csv',index=False)
    if len(em):pd.DataFrame(em).to_csv(d/'em.csv',index=False)
if __name__=='__main__':
    for n in (8,16):run(Path(sys.argv[1]),sys.argv[2],n)
