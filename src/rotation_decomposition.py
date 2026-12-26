"""S418. Exact averaging of lag coordinates over independent and common time origins."""
import sys
from itertools import product,permutations
from scipy.fft import rfft,irfft,next_fast_len
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from held_appliance import pool
from noise_pretraining import whiten,preprocess,smooth,filter_mean,directed,weights,D
from bag_boundary import aggregate,argprob
from appliance_eeg import hit,interval,idx,center,bits

HOME=BASE/'s418features'
OUT=BASE/'s418out'
KEYS=('circular_self','circular_cross','edge_self','edge_cross')


def center_rows(a):
    return a-a.mean(0)


def profile(z,win,m):
    """z is time-mean centered in every channel and candidate.
    Return 4 x K x (2m+1) array with candidate-centered coordinates.
    """
    k,t,c=z.shape
    assert m<t-len(win)+1
    lags=np.arange(-m,m+1)
    u=filter_mean(z,win)
    length=len(u[0])
    n=next_fast_len(2*length-1)
    def inner(F,G,size,denominator):
        H=np.einsum('klc,klc->kl',F.conj(),G)
        return irfft(H,n=size,axis=1)[:,lags]/denominator
    def split(F,size,divisor):
        return inner(F,F,size,divisor),inner(F,F.sum(0)[None]-F,size,divisor)
    F=rfft(u,n,axis=1)
    v,w=split(F,n,(length-abs(lags))*c)
    # Same untruncated period as the original time rotation group. Taking
    # valid indices after a uniform rotation samples every location equally.
    A=rfft(z,t,axis=1)*rfft(win,t)[None,:,None]
    a,b=split(A,t,t*c)
    array=np.stack([center_rows(v)for v in (a,b,v-a,w-b)])
    raw=center_rows(directed(u,m))
    np.testing.assert_allclose(array.sum(0),raw,atol=2e-10,rtol=2e-10)
    assert np.max(abs(array[[0,2]]-array[[0,2],:,::-1]))<1e-9
    return array


def extract(x,d):
    z,_=whiten(preprocess(x))
    return profile(z,smooth(d),2*d)


def check():
    rng=np.random.default_rng(418)
    checks=[]
    for k,t in ((2,13),(3,9),(4,7)):
        x=rng.normal(size=(k,t,5));m=2;win=smooth(4)
        z,_=whiten(preprocess(x))
        tensor=profile(z,win,m)
        R=[];common=[]
        for rolls in product(range(t),repeat=k):
            Y=np.stack([np.roll(a,s,axis=0)for a,s in zip(z,rolls)])
            F=center_rows(directed(filter_mean(Y,win),m))
            R.append(F)
            if len(set(rolls))==1:common.append(F)
        rev=profile(z[:,::-1],win,m)
        p=rng.permutation(k)
        err=dict(independent=abs(np.mean(R,axis=0)-tensor[0]).max(),common=abs(np.mean(common,axis=0)-tensor[:2].sum(0)).max(),
                  relabel=abs(profile(z[p],win,m)-tensor[:,p]).max(),reversal=abs(rev-tensor[:,:,::-1]).max())
        assert max(err.values())<1.e-10
        checks.append(dict(k=k,period=t,number=len(R),**err))
    tab(418,'algebra',checks)
    print(checks,flush=True)


def save(path,**kw):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb')as a:np.savez_compressed(a,**kw)
    tmp.replace(path)


def lee(name):
    frames,p,y,fd=pool(name)
    k=frames[0].k
    with np.load(BASE/'s412features'/(name+'.npz'))as a:prev=dict(a)
    with np.load(BASE/'s400scores'/(name+'-clock-lag.npz'))as a:check=a['F']
    import hashlib
    total=[]
    for j,f in enumerate(frames):
        with np.load(BASE/'s383features'/f.g/(f.stream+'.npz'))as a:S=a['sums'].astype(float)
        rng=np.random.default_rng(3900+int.from_bytes(hashlib.sha256(f.stream.encode()).digest()[:4],'big'))
        t=np.asarray(f.ticks)-f.ticks[0];ids=np.asarray(f.digits)-1
        noise=aggregate(rng.standard_normal((t[-1]+400,31)),t,ids)
        phase=np.stack([np.roll(a,rng.integers(len(a)),axis=0)for a in S])
        s4=aggregate(np.random.default_rng([40000,k,int(j),0]).normal(size=(t[-1]+400,31)),t,ids)
        h=np.stack([extract(a,D[k])for a in [S,phase,noise,s4]])
        for i in range(3):
            ix=3*j+i
            assert prev['trial'][ix]==j and prev['view'][ix]==['real','shift','noise'][i]
            np.testing.assert_allclose(h[i].sum(0),prev['X'][ix],atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(h[3].sum(0),check[j],atol=1e-7,rtol=1e-7)
        total.append(h)
    save(HOME/(name+'.npz'),X=np.stack(total),view=['real','shift','noise','clock'])
    print('verified',name,len(total),flush=True)


if __name__=='__main__':
    for group in sys.argv[1:]:
        if group=='check':check()
        else:lee(group)
