"""Exposure clocks on partially observed sequences at their native update times."""
import numpy as np

AGES=np.arange(4,1501)
INIT=('carry','fresh')

def timeline(steps,run,command,n,missing=3):
    """Inputs indexed by physical trial. Clocks advance even at unavailable early steps."""
    assert len(n)==len(steps)==len(command)==len(run)
    length=np.array([len(x) for x in steps])
    assert missing in (0,3) and np.all(length==np.maximum(np.asarray(n)-missing,0))
    assert np.all(np.diff(run)>=0)
    raw=np.full((np.sum(n),2),np.nan)
    prior=np.r_[0,np.cumsum(n)[:-1]]
    use=np.arange(len(raw))-np.repeat(prior,n)>=missing
    raw[use]=np.concatenate(steps)
    assert np.isfinite(raw[use]).all()
    return raw,prior,np.repeat(command,n),np.repeat(run,n)

def predictor(t,ix,run,ages,first_only=False):
    """Return T x 4 x length x 2 axes x moments. Only frames before each trial."""
    raw,prior,cmd,session=t
    start=prior[ix]
    ages=np.array(ages,dtype=int,ndmin=1)
    def seq(target):
        mask=cmd==target
        if run:mask&=session==run
        z=raw[mask]
        values=z[:,:,None] if first_only else np.stack([z,z*z],2)
        history=np.r_[np.zeros((1,2,values.shape[-1])),np.nancumsum(values,axis=0)]
        count=np.r_[0,np.isfinite(z[:,0]).cumsum()]
        top=np.r_[0,mask.cumsum()][start,None]
        a=np.maximum(0,top-ages)
        den=(count[top]-count[a])[:,:,None,None]
        num=history[top]-history[a]
        return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
    return np.stack([seq(i) for i in range(1,5)],axis=1)

def route(ds,swap=False):
    result=np.array([0,1 if ds=='Wang' else 0])
    return 1-result if swap else result

def selected(p,rows):
    """Stack balanced H and V moments on their respective axes."""
    return np.stack([p[:,2*r:2*r+2,:,i,:].mean(axis=1) for i,r in enumerate(rows)],axis=2)

def profiles(t,ix,observed,scale,rows,ages=AGES):
    assert ages[0]==4
    m=[selected(predictor(t,ix,r,ages,True),rows)[:,:,:,0] for r in (0,2)]
    err=np.stack([abs(v-observed[:,None])/scale for v in m],axis=1)
    keep=np.isfinite(err[:,:,0]).all(axis=1)
    assert np.array_equal(np.isfinite(err).all((1,2)),keep)
    return [err[keep[:,j],:,:,j] for j in range(2)]

def identify(profile,ages=AGES):
    assert profile.shape==(2,len(ages)) and np.isfinite(profile).all()
    r,j=np.unravel_index(profile.argmin(),profile.shape)
    return INIT[r],int(ages[j]),profile[r,j]

def pooled(t,ix,span=1500):
    raw,prior,_,_=t
    keep=np.isfinite(raw[:,0])
    z=raw[keep]
    history=np.r_[np.zeros((1,2,2)),np.cumsum(np.stack([z,z*z],axis=2),axis=0)]
    right=np.r_[0,keep.cumsum()][prior[ix]];left=np.maximum(0,right-span)
    assert np.all(right>left)
    return (history[right]-history[left])/(right-left)[:,None,None]

def valid(q):
    return (q[...,1]>q[...,0]**2)&np.isfinite(q).all(axis=-1)

def histories(t,ix,r,ds,m,init):
    pool=pooled(t,ix)
    assert valid(pool).all()
    a=predictor(t,ix,0,[m,750]);b=predictor(t,ix,r,[m])
    def get(mm,how,swap):
        rows=route(ds,swap)
        h=selected(a,rows)[:,mm];missing=np.zeros(h.shape[:2],bool)
        if how=='fresh':
            f=selected(b,rows)[:,0]
            missing=~valid(f)
            h=np.where(missing[...,None],h,f)
        bad=~valid(h)
        q=np.where(bad[...,None],pool,h)
        return q,missing,bad
    empty=np.zeros(pool.shape[:2],bool)
    return {'P':(pool,empty,empty),'learned':get(0,init,False),'750':get(1,'carry',False),
            'swapped':get(0,init,True),'opposite_init':get(0,INIT[1-INIT.index(init)],False)}
