"""S205 evaluate on held people. The certificate is not a blind time classifier."""
from pathlib import Path
from math import log2
import sys
import numpy as np
import pandas as pd
from target_measured import times,order
from coarse_graph import solve,certify,information,test_curve
from coarse_finite import graph_of
from coarse_time import frontier,log_certificate
from sit_contrast import logistic
from stats_common import describe

def error_bits(p):
    # 1-binary entropy at the best discriminability certified by TV.
    return 1+sum(z*log2(z) for z in (p,1-p) if z>0)

def latency(x,y):
    t=np.r_[x.ravel(),y.ravel()]
    return np.c_[np.minimum(t,3750.)/250.,np.isinf(t)],np.r_[np.ones(x.size,int),np.zeros(y.size,int)]

def scores(u,v,yval,n):
    f,g=yval.scores(u.ravel(),v.ravel())
    mix=lambda p:(n*p+.5)/(n+1)
    return np.r_[np.log2(2*mix(f)),np.log2(2*(1-mix(g)))]

def compatible(t,limit=3750):
    if not t.d:return
    ticks=np.r_[np.arange(limit+1),np.inf]
    f,g=t.scores(ticks,ticks)
    # At each tick check the minimum of all allowed column ceilings.
    early=np.minimum.accumulate(g[:-1])
    late=np.minimum.accumulate(g[:-1][::-1])[::-1]
    assert max(f)<=g[-1] and f[-1]<=min(g)
    if t.d<=limit:
        assert np.all(f[t.d:-1]<=early[:-t.d]) and np.all(f[:-(t.d+1)]<=late[t.d:])

def audit(x,y,d=250):
    s=frontier(x.ravel(),y.ravel(),d);compatible(s)
    xu,p=np.unique(x,return_counts=True);yu,q=np.unique(y,return_counts=True)
    edges=graph_of(xu,yu,d)
    leaves=solve(p,q,edges)
    blocks=certify(leaves,p,q,edges)
    np.testing.assert_allclose(information(blocks),s.info(),atol=1.e-12)
    np.testing.assert_allclose(log_certificate(*s.scores(x.ravel(),y.ravel())),s.info(),atol=1.e-12)
    for a,b in s.blocks()+blocks:
        if b:assert test_curve(blocks,a,b)==s.value(a,b)
    check=frontier(x.ravel(),y.ravel(),0)
    assert check.info()==0
    # A different binary experiment whose observation really is the delay alone.
    u=np.union1d(xu,yu)
    count_x=np.bincount(np.searchsorted(u,x.ravel()),minlength=len(u))
    count_y=np.bincount(np.searchsorted(u,y.ravel()),minlength=len(u))
    timing=information(list(zip(count_x,count_y)))
    acc=.5+.5*s.value()/s.mass
    info=s.info()
    if info+1.e-12<error_bits(acc):raise ArithmeticError('Improper cost')
    return dict(tv=2*acc-1,latent_acc=acc,one_cost_bits=error_bits(acc),all_cost_bits=info,
                excess_bits=info-error_bits(acc),no_separation=check.info(),
                time_hist_bits_resubstitution=timing,unique_motor=len(p),unique_idle=len(q),leaves=len(leaves)),s

def cross_fit(x,y,d=250,parity=False):
    n=len(x)
    folds=(np.arange(n)+1)%2 if parity else np.arange(n)
    z=[]
    for hold in np.unique(folds):
        test=np.flatnonzero(folds==hold);train=np.flatnonzero(folds!=hold)
        h=frontier(x[train].ravel(),y[train].ravel(),d);compatible(h)
        xx,yy=latency(x[train],y[train]);w,b=logistic(xx,yy)
        for person in test:
            u,v=x[person],y[person]
            log=scores(u,v,h,len(train))
            t,y0=latency(u,v)
            m=(t@w+b)*(2*y0-1)
            z.append(dict(person=person+1,train=len(train),test_id=hold,
               held_bits=log.mean(),motor_bits=log[:len(u)].mean(),idle_bits=log[len(u):].mean(),
               latency_bits=1-np.logaddexp(0,-m).mean()/np.log(2),latency_acc=.5+.5*np.sign(m).mean()))
    return pd.DataFrame(z)

def run(folder,prior,log,dest):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    summary=[];witness=[];blocks=[];summary_people=[]
    s=order(pd.read_csv(folder/'markers.csv'))
    for k,g in s.groupby('posture'):
        x,y=times(g)
        r,h=audit(x,y)
        for i,(a,b) in enumerate(h.blocks()):
            blocks.append(dict(posture=k,block=i,motor_mass=a,idle_mass=b,denominator=h.mass))
        for parity in [False,True]:
            px=cross_fit(x,y,parity=parity)
            px['posture']=k;px['partition']='split' if parity else 'loo'
            witness.append(px)
            for name,w in px.groupby('test_id') if parity else [('loo',px)]:
                q=describe(w.held_bits)
                summary_people.append(dict(posture=k,test=name,train=w.train.iloc[0],n=len(w),bits=w.held_bits.mean(),
                    positive=q['positive'],lo=q['lo'],hi=q['hi'],latency_bits=w.latency_bits.mean(),latency_acc=w.latency_acc.mean()))
            if not parity:r.update(held_bits=px.held_bits.mean(),latency_held_bits=px.latency_bits.mean(),latency_acc=px.latency_acc.mean())
        a=pd.read_csv(prior/'held.csv').query('posture==@k')
        assert len(a)==x.size+y.size
        for tag in ['score','LH_same']:
            r[tag+'_EEG_bits']=1-np.logaddexp(0.,-a[tag]*(2*a.motor-1)).mean()/np.log(2)
        summary.append(dict(posture=k,**r))
    pd.concat(witness).to_csv(log/'held.csv',index=False)
    pd.DataFrame(blocks).to_csv(dest/'masses.csv',index=False)
    a=pd.DataFrame(summary);a.to_csv(dest/'information.csv',index=False)
    b=pd.DataFrame(summary_people);b.to_csv(dest/'crossfit.csv',index=False)
    print(a.T.round(6).to_string());print(b.round(6).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
