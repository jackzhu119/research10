"""S390: train on no EEG. Empirical directed lag covariance of candidate means.

The observer is permutation equivariant in candidate rows, uses no event ticks
at inference and only knows the candidate count and array dimensions. Timing
is *generated* by the synthetic training experiment. No real target labels,
real positions, physical device labels, channel names or signals enter fit().
"""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from scipy.fft import rfft,irfft,next_fast_len
from donor_boundary import whiten
from lag_remainder import smooth,filter_mean
from bag_boundary import aggregate,preprocess,argprob
from appliance_eeg import idx,interval
from first_order import BASE,LCD,blocks,load_records,tab

OUT=BASE/'s390out'
D={4:64,6:70}


def directed(z,m):
    k,t,c=z.shape
    assert m<t
    n=next_fast_len(2*t-1)
    F=rfft(z,n,axis=1)
    S=F.sum(0)
    spec=np.einsum('klc,lc->kl',np.conj(F),S)
    a=irfft(spec,n,axis=1)
    steps=np.arange(-m,m+1)
    return a[:,steps]/((t-np.abs(steps))*c)


def features(sums):
    k=len(sums)
    d=D[k]
    q=preprocess(sums)
    z,rank=whiten(q)
    b=filter_mean(z,smooth(d))
    values=directed(b,2*d)
    return values-values.mean(0),rank


def generate(rng,k,disjoint=False):
    ids=np.concatenate([rng.permutation(k)for _ in range(10)])
    d=D[k]
    if disjoint:
        sums=rng.standard_normal((k,400,31))*np.sqrt(10.)
    else:
        t=np.r_[0,np.cumsum(d+rng.integers(-(d//8),d//8+1,len(ids)-1))]
        x=rng.standard_normal((400+t[-1],31))
        sums=aggregate(x,t,ids)
    return features(sums)[0],ids[0],ids[-1]


def synth_block(seed,k,n,disjoint=False):
    rng=np.random.default_rng(seed)
    v=[generate(rng,k,disjoint)for _ in range(n)]
    return tuple(map(np.stack,zip(*v,strict=True)))



def newton(X,y):
    """Same L2-regularized conditional softmax. Solve the smooth signed-lag
    problem by full Hessian steps instead of limited-memory steps."""
    from scipy.special import softmax,logsumexp
    from scipy.linalg import solve
    n,k,d=X.shape
    t=X[np.arange(n),y].sum(0)
    f=X.reshape(-1,d)
    w=np.zeros(d)
    def objective(w):
        return logsumexp((f@w).reshape(n,k),axis=1).sum()-t@w+.5*w@w
    for j in range(100):
        v=softmax((f@w).reshape(n,k),axis=1)
        mu=np.einsum('nk,nkd->nd',v,X)
        grad=mu.sum(0)-t+w
        if np.linalg.norm(grad)<1.e-5:return w
        h=(f.T*v.ravel())@f-mu.T@mu+np.eye(d)
        z=solve(h,grad,assume_a='pos')
        a=1.
        obj=objective(w)
        while objective(w-a*z)>obj-.01*a*(grad@z)+1.e-9:
            a*=.5
            if a<1.e-12:raise ArithmeticError('insufficient descent')
        w-=a*z
    raise ArithmeticError('not converged')


def fit(k):
    X,y,end=synth_block(39000+k,k,2048)
    scale=np.sqrt(np.mean(X*X))
    m=newton(X/scale,y)/scale
    v=newton(X/scale,end)/scale
    path=OUT/('frozen-%d.npz'%k)
    OUT.mkdir(exist_ok=True,parents=True)
    if path.exists():
        with np.load(path)as old:
            np.testing.assert_allclose(m,old['first'],atol=1.e-8)
            np.testing.assert_allclose(v,old['last'],atol=1.e-8)
    else:np.savez(path,first=m,last=v)
    print(k,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


def weights(k):
    with np.load(OUT/('frozen-%d.npz'%k))as a:return a['first'],a['last']


def validation():
    out=[];checks=[]
    for k in D:
        w,v=weights(k)
        p=OUT/('frozen-%d.npz'%k)
        checks.append(dict(k=k,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),n=2048,
             flip_cosine=w@v[::-1]/np.linalg.norm(w)/np.linalg.norm(v),
             first_weight_norm=np.linalg.norm(w),last_weight_norm=np.linalg.norm(v)))
        for null in [False,True]:
            X,y,end=synth_block(390030+k+10*null,k,1024,null)
            for name,t in [('first',w),('last',v)]:
                a=np.stack([argprob(u)for u in X@t])
                for task,target in [('first',y),('last',end)]:
                    hit=a[np.arange(len(a)),target]
                    out.append(dict(k=k,view='disjoint' if null else 'overlap',head=name,endpoint=task,n=len(hit),
                                    accuracy=hit.mean(),se=hit.std(ddof=1)/np.sqrt(len(hit))))
    tab(390,'frozen',checks);tab(390,'synthetic',out)
    print(pd.DataFrame(out).query("head==endpoint").round(5).to_string(index=False))


def real(g,data):
    rows=[]
    for f in blocks(data,g,'Q'):
        path=BASE/'s383features'/g/(f.stream+'.npz')
        with np.load(path)as a:S=a['sums'].astype(float)
        w,v=weights(f.k)
        rng=np.random.default_rng(3900+int.from_bytes(hashlib.sha256(f.stream.encode()).digest()[:4],'big'))
        t=np.asarray(f.ticks)-f.ticks[0]
        y=np.asarray(f.digits)-1
        z=aggregate(rng.standard_normal((400+t[-1],31)),t,y)
        for key,a in [('real',S),('recorded_clock_noise',z)]:
            for shift in [False,True]:
                b=np.stack([np.roll(u,rng.integers(len(u)),axis=0)for u in a]) if shift else a
                x,r=features(b)
                p=argprob(x@w);q=argprob(x@v)
                rows.append(dict(g=g,key=f.stream,person=f.person,view=key,shift=int(shift),rank=r,
                    first=p[y[0]],last=q[y[-1]],first_command=p[f.cue-1],last_command=q[f.cue-1],
                    reversed_first=p[y[-1]],reversed_last=q[y[0]],
                    **{'raw'+str(j):z for j,z in enumerate(x@w)}))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/(g+'.csv'),index=False)
    print(g,z.groupby(['view','shift'])[['first','last','first_command','last_command']].mean().round(4),flush=True)


def summary():
    rows=[];deltas=[]
    df=pd.concat([pd.read_csv(OUT/(g+'.csv')) for g in (*LCD,'BS')])
    for g in (*LCD,'BS','LCD'):
        sub=df[df.g.isin(LCD)if g=='LCD'else df.g==g]
        for kind,d in sub.groupby('view'):
            for key in ['first','last','first_command','last_command','reversed_first','reversed_last']:
                a=d.pivot_table(index=['g','person'],columns='shift',values=key)
                draw=idx(g,a.index.get_level_values('g'),seed=390)
                meta=dict(g=g,view=kind,endpoint=key,n=d.key.nunique(),persons=len(a))
                for i in [0,1]:rows.append(dict(**meta,shift=i,**interval(a[i].to_numpy(),draw)))
                deltas.append(dict(**meta,**interval((a[0]-a[1]).to_numpy(),draw)))
    tab(390,'transfer',rows);tab(390,'origin_effect',deltas)


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='fit':
            for k in D:fit(k)
        elif cmd=='validate':validation()
        elif cmd=='summary':summary()
        else:real(cmd,load_records(BASE/'s281'))
