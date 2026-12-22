"""S173. One-step reference intervention and exact observations on identical input."""
from functools import lru_cache
from pathlib import Path
import ctypes,subprocess,tempfile
import numpy as np
from paired_feedback import prefixes,first_images
from digital_partitions import refine

@lru_cache(maxsize=1)
def compiled():
    with tempfile.TemporaryDirectory() as dn:
        dst=Path(dn)/'race.so'
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',
            str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        f=ctypes.CDLL(str(dst)).race
    ptr=lambda d:np.ctypeslib.ndpointer(d,flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int]*3+[ctypes.c_double]+[ptr(np.float64)]*3+[ptr(np.int32)]*2
    f.restype=None
    return f

def finish(x,gain,states,cap):
    x=np.ascontiguousarray(x,dtype=float)
    mu,sd=np.ascontiguousarray(states[:2],dtype=float)
    if x.ndim!=1 or not 0<len(x)<=cap or not np.isfinite(x).all() or np.any(sd<=0) or not gain>0:
        raise ValueError('Bad input to first-contact comparison')
    n=len(mu)
    ticks=np.empty(n,np.int32);edges=np.empty_like(ticks)
    compiled()(n,len(x),cap,gain,x,mu,sd,ticks,edges)
    return ticks,edges

def compare(t,d,idx,truth,n,cap):
    """Do not use relative times after first, or impute unobserved contacts."""
    good=(d==truth)
    early=np.where(good,1,-1)
    score=np.where(t<t[idx],-early,np.where(t>t[idx],early[idx],np.where(d==d[idx],0,early[idx])))
    assert score[idx]==0
    unresolved=d==-1
    assert np.all(t<=n+1) and (not unresolved.any() or n<cap)
    # Same unknown conclusion on identical states with the same observed ticks
    # is not assumed. The bounds are conservative under missing responses.
    below=good.astype(float);above=below+unresolved
    return dict(race=score.mean(),win=(score>0).mean(),loss=(score<0).mean(),
        factual_known=int(not unresolved[idx]),factual_lower=below[idx],factual_upper=above[idx],
        alternate_lower=below.mean(),alternate_upper=above.mean(),
        benefit_lower=below[idx]-above.mean(),benefit_upper=above[idx]-below.mean(),
        anchor_code=int(d[idx]),anchor_tick=int(min(t[idx],n)))

def posterior(classes,code,anchor,truth):
    """Uniform over assigned directions, probability-weighted by cell size."""
    n=len(classes);h=n//2
    assert 0<=code<n and n==2*h
    sign=(1-2*int(anchor))*np.where(np.arange(n)<h,-1.,1.)
    count=np.bincount(classes)
    total=np.bincount(classes,weights=sign)
    mean=(total/count)[classes]
    assert abs(mean.mean())<1.e-12
    strict=np.where(abs(mean)==1,mean,0.)
    observed=1-2*int(truth)
    acc=(1+observed*mean)/2;own=(1+sign*mean)/2
    assert abs(own.mean()-(1+np.square(mean).mean())/2)<1e-12 and abs(acc.mean()-.5)<1e-12
    return dict(real=acc[code],virtual_truth=acc.mean(),virtual_write=own.mean(),
        real_strict=(1+observed*strict[code])*.5,virtual_strict_truth=(1+observed*strict.mean())*.5,
        virtual_strict_write=(1+np.mean(strict*sign))*.5)

def generate(x,L,gain,cap):
    classes=np.zeros(1,np.int32)
    for i in range(2,len(x)//2*2):
        states=prefixes(x[:i],L)
        d=first_images(states,x[i][0],gain).astype(np.int32)
        if i%2:classes=refine(np.tile(classes,2),d)
        t,s=finish(x[i],gain,states,cap)
        yield i,d,t,s,classes if i%2 else None

def grade(axis,x,obs,L,gain,y,edge,cap):
    assert len(x)==len(y)==len(obs)==len(edge) and (y[0:len(y)//2*2:2]!=y[1::2]).all()
    code=0
    for i,d,t,s,classes in generate(x,L,gain,cap):
        sign=1-2*int(y[i])
        if i%2:code+=int(y[i-1]!=y[0])<<(i//2-1)
        f=(d-2047.5)*sign
        action=.5*(1+np.sign(f))
        v=(obs[i][0]-2047.5)*sign
        r=compare(t,s,code,int(y[i])+1,len(x[i]),cap)
        t0=r.pop('anchor_tick');k0=r.pop('anchor_code')
        known=int(edge[i]>=0)
        exact=int(k0==edge[i] and t0==len(x[i]) and known)
        read=posterior(classes,code,y[0],y[i]) if i%2 else {}
        yield dict(axis=axis,slot='second' if i%2 else 'first',pair=i//2+1,commands=len(d),
              measured=v,measured_accuracy=.5*(1+np.sign(v)),movement=f[code],virtual=f.mean(),
              accuracy=action[code],virtual_accuracy=action.mean(),shift=f[code]-f.mean(),
              sign_shift=action[code]-action.mean(),absolute_shift=np.mean(abs(f-f[code])),
              match=int(abs(obs[i][0]-d[code])<1e-6),contact_known=known,contact_match=exact,
              contact_correct=int(edge[i]==y[i]+1),**r,**read)
