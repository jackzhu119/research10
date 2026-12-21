"""S144. Four-class calibration with the same named central electrodes across sources."""
from pathlib import Path
from dataclasses import dataclass
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.io import loadmat
from sklearn.covariance import oas,LedoitWolf
from multisite_source import native_path,columns,WIDE,sha,sample
from wide_source import filtering
from zju_source import verify

def covs(x):
    """Trace-one OAS on the 13-dimensional average-reference subspace."""
    x=np.asarray(x,float)
    if x.ndim!=3 or x.shape[1]!=14 or not np.isfinite(x).all():raise ValueError
    y=helmert(14)@(x-x.mean(2,keepdims=True))
    n=y.shape[2];k=y.shape[1]
    empirical=(y@y.transpose(0,2,1))/n
    tr=np.trace(empirical,axis1=1,axis2=2)
    if not np.all(tr>0):raise ValueError('Flat signal')
    mu=tr/k
    alpha=(empirical**2).mean((1,2))
    den=(n+1.)*(alpha-mu**2/k)
    shrink=np.minimum(np.divide(alpha+mu**2,den,where=den>0,out=np.ones_like(den)),1.)
    r=empirical*(1-shrink[:,None,None])+(mu*shrink)[:,None,None]*np.eye(k)
    a,b=oas(y[0].T,assume_centered=True)
    np.testing.assert_allclose(a,r[0],rtol=1.e-9,atol=1.e-10)
    np.testing.assert_allclose(b,shrink[0],atol=1.e-10)
    return r/tr[:,None,None]

def spectral(C,fn):
    d,u=np.linalg.eigh(C)
    if not np.all(d>0):raise ValueError('Nonpositive covariance')
    return (u*fn(d)[...,None,:])@u.swapaxes(-1,-2)

def tangent(x,r):
    a=spectral(r@x@r.T,np.log)
    i,j=np.triu_indices(r.shape[0])
    return a[:,i,j]*np.sqrt(np.where(i==j,1.,2.))

@dataclass
class Calibrated:
    r:np.ndarray
    w:np.ndarray
    b:np.ndarray
    def predict(self,c):return tangent(c,self.r)@self.w.T+self.b

def fit(c,y,k=4):
    if not (len(c)==len(y) and set(y)==set(range(k))):raise ValueError
    a=spectral(c.mean(0),lambda x:1/np.sqrt(x))
    z=tangent(c,a)
    centers=np.stack([z[y==v].mean(0) for v in range(k)])
    pooled=LedoitWolf(assume_centered=True).fit(z-centers[y])
    w=centers@pooled.precision_
    return Calibrated(a,w,-.5*(w*centers).sum(1))

def bands(x,fs,onset):
    n=int(fs)
    assert n%2==0
    assert x.ndim==3 and x.shape[1]==14 and onset>=fs and onset+n*5//2<=x.shape[-1]
    v=filtering(filtering(x,fs,(1.,40.)),fs,(8.,30.))
    return dict(task=covs(v[:,:,onset+n//2:onset+n*5//2]),pre=covs(v[:,:,onset-n:onset]))

def source(root,prev,p,lead,seen,folder):
    current=prev/f'ZJU-{p:03}.npz'
    independent=pd.read_csv(prev/'receipts.csv').set_index('file').loc[current.name]
    if sha(current)!=independent.sha256:raise ValueError
    info={};d=[]
    def add(k,item):info.setdefault(k,[]).append(item)
    with np.load(current) as old:
        for day in [1,2]:
            for run,phase in enumerate(['calibration','feedback'],1):
                f=native_path(root,'ZJU',f'sub-{p:02}/s{day}_{phase}.mat')
                v=loadmat(f,simplify_cells=True);x=v['EEG_data'];y=v['labels'].astype(int)-1
                n=(240,160)[run-1]
                assert x.shape==(62,1280,n) and np.isfinite(x).all() and len(y)==n
                keys=[sha256(a.tobytes()).hexdigest() for a in x.transpose(2,0,1)]
                if len(set(keys))!=n or seen.intersection(keys):raise ValueError('Repeated MI4 trial')
                seen.update(keys)
                good=np.all(np.sort(y.reshape(-1,4),axis=1)==np.arange(4),axis=1)
                assert good.all()
                u=x[lead].transpose(2,0,1)
                idx=(old['visit']==day)&(old['run']==run)
                np.testing.assert_array_equal(old['y'][idx],y[y<2])
                np.testing.assert_array_equal(sample(u[y<2][:,columns(WIDE)],256,np.full(sum(y<2),256)),old['wave'][idx])
                both=bands(u,256,256)
                for k,w in both.items():add(k,w)
                add('day',np.full(n,day));add('phase',np.full(n,phase));add('y',y);add('index',np.arange(n));add('digest',keys)
                d.append(dict(day=day,phase=phase,trials=n,checked=sum(y<2),packets=len(good),
                              unique=len(set(keys)),ordered=good.sum(),people=1))
    path=folder/f'MI4-{p:03}.npz'
    np.savez_compressed(path,**{k:np.concatenate(v) for k,v in info.items()})
    return d,dict(dataset='MI4',person=p,file=path.name,bytes=path.stat().st_size,sha256=sha(path))

def run(root,prev,folder,dest):
    verify(root)
    names=pd.read_csv(root/'ZJU/62channels_gNautilus.ced',sep='\t').labels
    lead=columns(names,WIDE)
    mapping=(root/'ZJU/README.md').read_text()
    assert '| 3          | tongue MI' in mapping and '| 4          | both-feet MI' in mapping
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    rec=[];stats=[];seen=set()
    for p in range(1,16):
        q,r=source(root,prev,p,lead,seen,folder)
        rec.append(r);stats.extend(q)
    assert len(seen)==12000
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    a=pd.DataFrame(stats).groupby(['day','phase']).sum()
    a.to_csv(dest/'source.csv');print(a.to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
