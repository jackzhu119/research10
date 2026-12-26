"""S415. Fully crossed additive and exactly orthogonal matched controls."""
import itertools,sys,time
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from held_appliance import pool,data
from nuisance_pairs import norm,nuisance,restore,save,OUT as CHK
from transfer_panel import OUT as REF
from bag_boundary import aggregate,preprocess
from appliance_eeg import idx,interval,hit,bits

OUT=BASE/'s415out'
NFFT=8192


def spectrum(name,fold):
    """Hermitian covariance averaged over participants' candidate rows in the training pool.
    Linear PSD interpolation is done before spectral square roots.
    """
    _,_,_,ids=pool(name)
    q=np.flatnonzero(ids!=fold)
    acc=np.zeros((201,31,31),dtype=complex)
    total=0
    for j in range(0,len(q),48):
        x=data(name,'real',q[j:j+48])[0]
        f=np.fft.rfft(x,norm='ortho').transpose(2,0,1)
        acc+=f.transpose(0,2,1)@f.conj()
        total+=len(x)
    acc/=total
    assert np.max(abs(acc-acc.swapaxes(1,2).conj()))<1.e-8
    freq=np.linspace(0,200,NFFT//2+1)
    j=np.minimum(199,np.floor(freq).astype(int))
    a=(freq-j)[:,None,None]
    cov=(1-a)*acc[j]+a*acc[j+1]
    e,V=np.linalg.eigh(cov)
    assert e.min()>-1e-8*e.max()
    L=V*np.sqrt(np.maximum(e,0))[:,None,:]
    # At the two boundary modes draw exclusively real coefficients.
    L[[0,-1]]=np.linalg.eigh(cov[[0,-1]].real)[1]*np.sqrt(np.maximum(
        np.linalg.eigvalsh(cov[[0,-1]].real),0))[:,None,:]
    err=max(np.max(abs(L[z:z+64]@L[z:z+64].swapaxes(1,2).conj()-cov[z:z+64]))for z in range(0,len(L),64))
    assert err<1.e-7
    save(OUT/(name+'-spectrum-'+str(fold)+'.npz'),cov=acc,individuals=len(set(pool(name)[1][q])),
             blocks=len(q),rows=total,max_error=err,nfft=NFFT)
    return L


def carrier(f,index,L):
    """Fresh Gaussian coefficients, no true sensor data used here."""
    t=np.array(f.ticks)-f.ticks[0]
    assert t[-1]+400<NFFT
    rng=np.random.default_rng([41500,f.k,int(index)])
    z=np.fft.rfft(rng.standard_normal((NFFT,31)),axis=0,norm='ortho')
    s=(L@z[...,None])[...,0]
    x=np.fft.irfft(s,axis=0,norm='ortho')
    v=preprocess(aggregate(x,t,np.array(f.digits)-1))
    return v/norm(v)


def project(x,u):
    """x and u are unpermuted K x time x sensor arrays. Role-equivariant projection."""
    assert u.shape==x.shape
    A=x.reshape(len(x),-1)
    U=u.reshape(len(u),-1)
    _,s,v=np.linalg.svd(A,full_matrices=False)
    j=s>np.finfo(float).eps*max(A.shape)*s.max()
    v=v[j]
    residual=U-(U@v.T)@v
    R=residual.reshape(x.shape)
    removed=1-norm(R).item()**2
    R=R/norm(R)
    err=np.max(abs(A@R.reshape(len(x),-1).T))/A.shape[1]
    assert err<1e-9
    return R,(int(j.sum()),removed,err)


def arrangements(k):
    cyc=np.stack([np.roll(np.arange(k),j)for j in range(k)])
    if k==6:return cyc
    assert k==4
    non=[p for p in itertools.permutations(range(4))if not (cyc==p).all(1).any()]
    P=np.concatenate([cyc,np.array(non)],0)
    assert len(P)==len(np.unique(P,axis=0))==24
    assert np.all(np.stack([np.bincount(q)for q in P.T])==6)
    return P


def trial(name,mode,fold,orth,L=None):
    frames,people,y,b=pool(name)
    k=frames[0].k
    dest=OUT/('%s-%s-%d-%d.npz'%(name,mode,fold,int(orth)))
    if dest.exists():return
    test=np.flatnonzero(b==fold)
    with np.load(REF/('group-'+name+'-real-real.npz'))as z:ref=z['remove_empirical']
    scorer=restore(name,fold)
    P=arrangements(k)
    n=len(P)
    with_old=not orth
    if with_old:
        assert name=='LCD'
        with np.load(CHK/(name+'-'+mode+'-'+str(fold)+'.npz'))as a:
            assert np.array_equal(test,a['test'])
            old={key:a[key+'_1.0']for key in ('svm','joint','lag','fixed_svm','rms')}
    result={}
    start=time.monotonic()
    checks=[]
    step=max(1,48//n)
    for lo in range(0,len(test),step):
        ix=test[lo:lo+step]
        raw=data(name,'real',ix)[0].reshape(len(ix),k,31,400).transpose(0,1,3,2)
        N=[]
        for i,x in zip(ix,raw):
            u=nuisance(frames[i],i,mode)if L is None else carrier(frames[i],i,L)
            if orth:
                u,c=project(x,u)
                checks.append(c)
            N.append(u)
        total=raw[:,None]+np.stack(N)[:,P]
        power=norm(total)
        if orth:assert abs(power-np.sqrt(2.)).max()<1.e-9
        # Full orbit evaluated from scratch including cyclic arm to check for numerical drift.
        s=scorer((total/power).reshape(-1,k,400,31),np.repeat(ref[ix],n,axis=0))
        bundle={m:z.reshape(len(ix),n,k)for m,z in s.items()}
        bundle['rms']=power.reshape(len(ix),n)
        for key,z in bundle.items():
            if with_old:np.testing.assert_allclose(z[:,:k],old[key][lo:lo+len(ix)],atol=1.e-7,rtol=1.e-7)
            result.setdefault(key,[]).append(z)
    values={key:np.concatenate(w)for key,w in result.items()}
    if with_old and mode=='clock':
        with np.load(CHK/(name+'-full-'+str(fold)+'.npz'))as a:
            subset=np.searchsorted(test,a['test'])
            brute=np.array(list(itertools.permutations(range(k))))
            order=[list(map(tuple,brute)).index(tuple(q))for q in P]
            for key,value in values.items():
                np.testing.assert_allclose(value[subset],a[key+'_1.0'][:,order],rtol=1.e-7,atol=1.e-7)
    save(dest,test=test,checks=np.array(checks),**values)
    print(name,mode,fold,orth,len(test),round(time.monotonic()-start,1),flush=True)


def run(name,begin=0,end=5):
    OUT.mkdir(exist_ok=True)
    for fold in range(begin,end):
        for orth in ([False,True]if name=='LCD'else [True]):
            for mode in ['clock','independent','colored']:
                trial(name,mode,fold,orth)
        if not (OUT/(name+'-spectral-%d-1.npz'%fold)).exists():
            L=spectrum(name,fold)
            trial(name,'spectral',fold,True,L)
            del L


if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
