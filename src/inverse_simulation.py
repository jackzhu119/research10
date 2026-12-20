"""S41. Continuous, overshooting, and time-permuted terminal samples."""
from pathlib import Path
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from inverse_projection import Design,unit,solve,orient,agree,project,cosines,score,ORIENTATIONS,edges

def generate(seed,shared,blocks=28):
    rng=np.random.default_rng(seed)
    d=6;trials=25;cap=151
    n=blocks*trials
    W=unit(rng.normal(size=(2,d)))
    target=np.concatenate([rng.permutation(np.resize([1,2,3,4],trials)) for _ in range(blocks)])
    prior=rng.normal(scale=.15,size=(n,2,d))
    factor=rng.normal(size=(n,2,d,d))
    cov=(factor@factor.swapaxes(-1,-2))/d+np.eye(d)
    if shared:prior[:,1]=prior[:,0];cov[:,1]=cov[:,0]
    mixing=unit(rng.normal(size=(d,d)))
    signal=rng.normal(size=(n,cap+1,d))@mixing
    x=lfilter([np.sqrt(1-.75**2)],[1.,-.75],signal,axis=1)[:,1:]
    x+=rng.normal(scale=.14,size=(n,1,d))
    request=W[(target-1)//2]*np.where(target%2==1,1.,-1.)[:,None]
    x+=.38*request[:,None,:]
    x*=np.exp(rng.normal(scale=.25,size=(blocks,1,d))).repeat(trials,0)
    scale=np.sqrt(np.einsum('naij,ai,aj->na',cov,W,W))
    pos=((x@W.T-np.einsum('nad,ad->na',prior,W)[:,None,:])/scale[:,None,:]).cumsum(axis=1)
    h=rng.uniform(12,20,size=blocks).repeat(trials)
    beyond=abs(pos)>=h[:,None,None]
    first=np.where(beyond.any((1,2)),beyond.any(2).argmax(1),cap-1)
    early=first<cap-1
    row=np.arange(n)
    prev=pos[row,first-1].copy();prev[first==0]=0.
    delta=pos[row,first]-prev
    frac=(np.sign(delta)*h[:,None]-prev)/delta
    lam=frac.min(axis=1)
    lam[~early]=1.
    assert np.all((lam>=0)&(lam<=1+1e-12))
    summed=x.cumsum(axis=1)
    actual=summed[row,first]
    exact=actual-(1-lam)[:,None]*x[row,first]
    fake=np.roll(first.reshape(blocks,trials),1,axis=1).ravel()
    assigned=np.repeat(np.arange(blocks),trials)
    def design(total,steps,mask):
        return Design(total[:,None,:]-steps[:,None,None]*prior,cov,assigned,mask)
    cases={'continuous':design(exact,first+lam,early),
           'stepped':design(actual,first+1,early),
           'permuted':design(summed[row,fake],fake+1,fake<cap-1)}
    np.testing.assert_allclose(abs(project(cases['continuous'],W)[early]).max(1),h[early],rtol=1e-11)
    np.testing.assert_allclose(project(cases['stepped'],W),pos[row,first],atol=1e-11)
    return W,target,cases

def study(index):
    shared=index%2==0
    true,cmd,cases=generate(410000+index,shared)
    split=cases['stepped'].block<20
    test=cases['stepped'].subset(~split)
    y=edges(project(test,true))
    results=[]
    for kind,full in cases.items():
        cal=full.subset(split)
        fit,all_fits=solve(cal,414000+index)
        w=fit['w']
        cov=cosines(w,true)
        names,votes=orient(project(cal,w),cmd[split],cal.early)
        q=project(test,w)
        acc=agree(q,y,names)
        best=max(agree(q,y,[p])[test.early].mean() for p in ORIENTATIONS)
        results.append(dict(problem=index,reference='common' if shared else 'own',design=kind,
           calibration_events=cal.early.sum(),test_events=test.early.sum(),
           cosine_mean=cov.mean(),cosine_worse=cov.min(),cost=fit['cost'],true_cost=score(cal,true),
           test_cost=score(test,w),test_true_cost=score(test,true),accurate=100*acc[test.early].mean(),
           target_only=100*np.mean((cmd[~split]==y)[test.early]),orbit_upper=100*best,
           starts=len(all_fits),successful=sum(r['success'] for r in all_fits),best_start=fit['start'],
           median_cost=np.median([r['cost'] for r in all_fits]),ties=len(names),gradient=fit['max_gradient']))
    return results

def run(dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    with Pool(jobs) as pool:
        t=pd.DataFrame([row for rows in pool.imap(study,range(24)) for row in rows])
    t.to_csv(dest/'problems.csv',index=False)
    fields=['cosine_mean','cosine_worse','cost','true_cost','test_cost','test_true_cost','accurate','target_only','orbit_upper','successful']
    g=t.groupby(['design','reference'])[fields].mean()
    g.to_csv(dest/'summary.csv')
    print(g.round(5).to_string())

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 1)
