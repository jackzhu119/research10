"""S725-6. Freeze prescriptions before seeing intact extension performance.
All intact and fallen-site models use calibration only. Simulated persistent
loss is given; no failed-site voltage is an input to a surviving pair head.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from lead_choice import (PLAN,VOTE,CHOICE,ASSESS,JOBS,GIP,SCHEMES,check,locked,path,tab,
                        BASE,ROOT,digest,head,moments,margin,save)
from lead_transfer import pairs,PAIRED
import reserve_site as arm

WITHIN=BASE/'s725prescribe'
TRANSFER=BASE/'s726prescribe'


def cases():
    for j in JOBS:yield 725,j,j
    for g in PAIRED:
        for d in pairs(g):
            for a,b in d:yield 726,a,b


def file(n,d,base=None):
    return path(d,base if base is not None else WITHIN if n==725 else TRANSFER)


def seal(n,base=None):
    return digest([file(j,d,base)for j,s,d in cases()if j==n])


def verify(n):
    assert seal(n)==pd.read_csv(ROOT/f'results/S{n}/seal.csv').to_dict('records')[0]


def strategy(e,v,x,y,f):
    t,_,_=arm.alternatives(e,v)
    cv=np.array([arm.validate(x[:,j],y,f)for j in t])
    triples,ix,w=arm.policy(e,v,cv)
    np.testing.assert_array_equal(t,triples)
    a=np.stack([w[u]for u in arm.METHODS])
    np.testing.assert_allclose(a.sum(1),1.)
    np.testing.assert_allclose(np.bincount(ix[:,2],weights=a[0],minlength=len(v)),arm.weights(v))
    # Verify the exact preservation of the original pair under adding a spare.
    r=v[ix]
    assert a[0]@r.min(1)>=np.max(a@r.min(1))-1e-12
    assert a[1]@cv>=np.max(a@cv)-1e-12
    assert a[3]@r.mean(1)>=np.max(a@r.mean(1))-1e-12
    return dict(triples=t,survivors=ix,probability=a,cv=cv,methods=arm.METHODS)


def models(x,y,t):
    return np.array([np.r_[w,b]for w,b in (arm.fit(x[:,h],y)for h in t)])


def one(job):
    n,s,d=job
    (N,k,R,x,y,_,_,_),plans,e=locked(d)
    if n==725:
        with np.load(path(s,VOTE))as q:
            np.testing.assert_array_equal(e,q['pairs'])
            v=q['scores'][:,:,-1].mean(0)
        st=strategy(e,v,x,y,plans[:,2])
        with np.load(path(s,CHOICE))as q:
            np.testing.assert_array_equal(arm.weights(v),q['policy'][0,SCHEMES.index('command')])
    else:
        with np.load(file(725,s))as q:
            np.testing.assert_array_equal(e,q['pairs'])
            st={k:q[k]for k in ['triples','survivors','probability','cv','methods']}
        with np.load(path(s,PLAN))as a,np.load(path(d,PLAN))as b:np.testing.assert_array_equal(a['sites'],b['sites'])
    h=models(x,y,st['triples'])
    save(file(n,d),**st,parameters=h,pairs=e,source=s)
    w=st['probability']
    return dict(dataset=d[0],records=1,extensions=len(h),validation_fits=(40*len(h)if n==725 else 0),
                protected_vs_intact=int(not np.allclose(w[0],w[1])),
                protected_vs_average=int(not np.allclose(w[0],w[3])))


def main():
    for f in (PLAN,VOTE,CHOICE,ASSESS):check(f)
    for n in (725,726):
        jobs=[j for j in cases()if j[0]==n]
        with ProcessPoolExecutor(max_workers=3)as pool:d=pd.DataFrame(pool.map(one,jobs))
        tab(n,'prescriptions',d.groupby('dataset').sum().reset_index())
        tab(n,'seal',[seal(n)])
        verify(n)
        print(n,d.sum(numeric_only=True).to_dict(),flush=True)

if __name__=='__main__':main()
