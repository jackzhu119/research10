"""S518. Conditional design simulation and an operational, history-only forecaster."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
import pandas as pd
from first_order import BASE,tab
from fit_views import CHECK
from fit_forecasts import load
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s518out'
SYMBOLS=28
DRAWS=4096
NAMES=['auc','early','late','unique','carry','repeated_target']


def first_pair(n,m,k):
    """First element in union is A-only, shared, or B-only respectively."""
    if min(n,m)<2 or not 0<=k<=min(n,m):raise ValueError('overlap')
    p=((n-k)*k/m+k*(k-1)/(m-1))/(n+m-k)
    out=.5-m*k*(m-k)/(2*(n+m-k)*(m-1)**2)
    np.testing.assert_allclose(out,.5+.5*(m*p-k)/(m-1),rtol=0,atol=2.e-15)
    return p,out


def select():
    v=pd.read_csv(CHECK/'inquiries.csv')
    a=v[v.phase=='cal'].groupby('file').agg(count=('n','size'),lo=('n','min'),hi=('n','max'),
           present=('positive','sum'),people=('person','first'),task=('mode','first'))
    a['default']=a['count'].eq(55)&a.present.eq(50)&a.lo.eq(14)&a.hi.eq(14)
    assert len(a)==88 and a.default.sum()==72
    return a


def displays(f):
    z=load('display',f)['code'].reshape(55,14).astype(int)
    # Erase presentation order, including the realized requested slot.
    groups=np.sort(z,axis=1)
    if np.any(np.diff(groups,axis=1)<=0):raise ValueError('invalid set')
    return groups


def random_absence(draws,rng):
    positions=rng.random((draws,55)).argsort(1)
    return positions>=5


def simulate(groups,flags,rng,mode):
    """Only groups[:j+1] and the simulated schedule affect the vote at j."""
    n,m=groups.shape
    if n!=flags.shape[1]or flags.dtype!=bool:raise ValueError('expected a Boolean presence array')
    if mode not in ('priority','uniform'):raise ValueError('assignment rule')
    r=len(flags)
    priority=np.argsort(rng.random(size=(r,SYMBOLS)),axis=1)
    available=priority.copy()
    last=np.full(r,-1,int);events=np.full((r,n),-1,np.int8);rows=np.arange(r)
    for j,values in enumerate(groups):
        excluded=np.setdiff1d(np.arange(SYMBOLS),values,assume_unique=True)
        absent=excluded[rng.integers(len(excluded),size=r)]
        draw=values[rng.integers(m,size=r)]
        if mode=='priority':
            order=available[:,values]
            order[last[:,None]==values]=SYMBOLS
            k=order.argmin(1)
            eligible=order[rows,k]<SYMBOLS
            draw[eligible]=values[k[eligible]]
            consume=eligible&flags[:,j]
            available[rows[consume],draw[consume]]=SYMBOLS
        last=np.where(flags[:,j],draw,absent)
        events[:,j]=np.where(flags[:,j],draw,-1)
    return events


def forecast(groups,draws,seed):
    rng=np.random.default_rng(seed)
    a=random_absence(draws,rng)[:,:len(groups)]
    z=simulate(groups,a,rng,'priority')
    tallies=(z[:,:,None]==groups[None,:,:]).sum(0)
    np.testing.assert_array_equal(tallies.sum(1),a.sum(0))
    return tallies


def describe(groups,selected):
    n,m=groups.shape
    y=np.asarray(selected,int)
    if y.ndim==1:y=y[None]
    assert y.shape[1]==n
    flags=y>=0
    if not np.all(flags==flags[:1]):raise ValueError('one conditional presence sequence')
    P=np.zeros((n,SYMBOLS),int)
    P[1:]=np.eye(SYMBOLS,dtype=np.int8)[groups[:-1]].sum(1)
    j=np.arange(n)
    k=P[j[:,None],groups].sum(1)
    positive=P[j[None,:],y]
    rank=.5+.5*(m*positive-k)/(m-1)
    ok=flags[0];sequence=y[:,ok]
    all_auc=rank[:,ok]
    distinct=1+(np.diff(np.sort(sequence,axis=1),axis=1)!=0).sum(1)
    repeated=(sequence[:,1:]==sequence[:,:-1]).mean(1)
    return np.column_stack([all_auc.mean(1),all_auc[:,:28].mean(1),all_auc[:,28:].mean(1),
                           distinct,positive[:,ok].mean(1),repeated])


def run_one(f):
    groups=displays(f)
    # This part has no access to the presence flags.
    prediction=forecast(groups,DRAWS,[518,0,f])
    z=load('answers',f)['target'].reshape(55,14)
    a=np.broadcast_to(z.any(1),(DRAWS,len(z)))
    stats={}
    for stream,method in enumerate(['uniform','priority'],1):
        rng=np.random.default_rng([518,stream,f])
        picks=simulate(groups,a,rng,method)
        stats[method]=describe(groups,picks)
    save(OUT/'sim'/f'{f:03d}.npz',prediction=prediction,**stats)


def run():
    v=select()
    files=list(v[v.default].index)
    with ProcessPoolExecutor(3)as pool:
        for i,_ in enumerate(pool.map(run_one,files),1):
            if i%20==0:print(i,flush=True)
    s=digest(list((OUT/'sim').glob('*.npz')))
    assert s['files']==72
    tab(518,'seal',[s]);print(s)


if __name__=='__main__':run()
