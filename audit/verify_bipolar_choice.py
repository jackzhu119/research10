"""Software replay, no method selection. Validate the portable two-site
routine against all S717 recorded same-command plans plus S719 with the
second pair read directly from original measured channel bins."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np,pandas as pd
from bipolar_choice import choose,means,refit,evaluate,selection
from lead_choice import (BASE,tab,PLAN,VOTE,CHOICE,ASSESS,JOBS,locked,check,path,SCHEMES,
                     GIP,NAMES,inputs,fr,auc)
from lead_transfer import direct
from forward_command import exact_choice
from lead_outcome import task


def validate(job):
    (n,k,R,x,y,r,b,t),plan,ps=locked(job)
    g=job[0]
    if g=='Lee'or g in GIP:
        cx,qx=direct(job)
        if g in GIP:cx,qx=[means(v,128)for v in (cx,qx)]
    elif g in NAMES:
        state=inputs(job)
        cx,qx=[means(state[i],128)for i in (3,6)]
    else:cx,qx=x,b
    block=np.arange(len(y))//(R*n)
    pairs,performance,rank=choose(cx,y,block,plans=plan[:,2])
    np.testing.assert_array_equal(pairs,ps)
    with np.load(path(job,VOTE))as a:
        diff=np.max(np.abs(performance-a['scores'][:,:,-1]))
    assert diff<1e-10
    with np.load(path(job,CHOICE))as a:
        np.testing.assert_array_equal(rank,a['policy'][0,SCHEMES.index('command')])
    a,answer,_=task(job,n,k,R,t)
    err=0.;mismatches=0;full=0
    with np.load(path(job,ASSESS))as u:
        fitted=u['weights']
        for ix in np.flatnonzero(rank):
            pair=pairs[ix]
            fit=refit(cx[:,pair],y)
            value=evaluate(qx[:,pair],fit)
            original=(b[:,pair[0]]-b[:,pair[1]])@fitted[ix,:12]+fitted[ix,-1]
            err=max(err,abs(value-original).max())
            np.testing.assert_allclose(value,original,rtol=1e-7,atol=1e-7)
            credit,_,_=exact_choice(a,value,answer,n,k)
            mismatches+=int(np.sum(credit!=u['correct'][ix]))
            full+=credit.size
    assert mismatches==0
    return dict(dataset=g,records=1,choices=len(pairs),fits=40*len(pairs),max_auc_delta=diff,max_score_delta=err,
                 checked_decisions=full,credit_changes=mismatches)


def main():
    for f in (PLAN,VOTE,CHOICE,ASSESS):check(f)
    with ProcessPoolExecutor(max_workers=4)as pool:
        d=pd.DataFrame(pool.map(validate,JOBS))
    tab(722,'validation',d.groupby('dataset').agg({k:('max'if k.startswith('max_')else'sum')
             for k in d.columns if k!='dataset'}).reset_index())
    print(d.drop(columns='dataset').sum().to_dict())
    assert len(d)==256 and d.choices.sum()==9480 and d.fits.sum()==379200

if __name__=='__main__':main()
