"""S82. Transport an occupancy equation with fixed physical gain and no motion refitting."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from occupancy import rolling
from startup_moments import METHODS,location_scale
from repr_blocks import READERS,jobs
from exit_balance import canonical,paths
from continuous_clock import signflip
from stats_common import describe,holm

def measurements(base,b):
    rep,rule=canonical(b);a=b.project(rep)
    table,size=rolling(a,rule);mu,sd=location_scale(table)
    xy=paths(base,b)
    velocity=np.concatenate([np.diff(p,axis=0)[3:] for p in xy])
    x=np.concatenate([t[3-a.missing:-1] for t in a.x])
    num=np.maximum(0,a.n-4);l=len(a.n)
    assert len(x)==num.sum() and x.shape==velocity.shape
    group=np.repeat(np.arange(l),num)
    out=[]
    for j in range(a.dim):
        count=size[:,j]
        on=(count>0).sum(axis=1)
        tag=np.where(on==0,'empty',np.where(on==1,'single',np.where(count.min(1)<rule[2],'partial','full')))
        label=b.axis if a.dim==1 else ['2X','2Y'][j]
        vv=velocity[:,j]
        available=np.isfinite(vv)
        good=available&np.isfinite(sd[group,j,:]).all(1)
        ix=group[good]
        pred=(x[good,j,None]-mu[ix,j])*54.6/sd[ix,j]
        err=vv[good,None]-pred
        def total(y):return np.bincount(ix,weights=y,minlength=l)
        shift=pred[:,1]-pred[:,0]
        stats=dict(dataset=b.dataset,person=b.person,visit=b.visit,axis=label,
            phase=np.where(a.run==1,'first','later'),state=tag,events=np.ones(l,int),
            nominal=num,finite=np.bincount(group[available],minlength=l),used=np.bincount(ix,minlength=l),
            sse=total(err[:,1]**2),numerator=total(err[:,0]*shift),
            denom=total(shift*shift),within=total(abs(err[:,1])<1.),
            **{k:total(abs(err[:,h])) for h,k in enumerate(METHODS)})
        out.append(pd.DataFrame(stats))
    return pd.concat(out,ignore_index=True)

KEY=['dataset','axis','phase','state']
METRICS=['events','nominal','finite','used','sse','numerator','denom','within',*METHODS]
def collect(job):
    base,ds,p=job
    d=pd.concat((measurements(base,b) for b in READERS[ds](base,p)),ignore_index=True)
    return d.groupby(KEY+['person','visit'])[METRICS].sum().reset_index()

def summarize(t):
    coverage=t.groupby(KEY+['visit'])[['events','nominal','finite','used']].sum().reset_index()
    scores=[];tests=[]
    for tag,d in t.groupby(KEY):
        ds,axis,phase,state=tag
        stats=dict(zip(KEY,tag))
        s=d.groupby('person')[METRICS].sum()
        r=s[s.used>0]
        if not len(r):continue
        z=r[list(METHODS)].div(r.used,axis=0)
        b=r.numerator/r.denom.replace(0,np.nan)
        scores.append(dict(**stats,people=len(r),events=s.events.sum(),nominal=s.nominal.sum(),finite=s.finite.sum(),
           used=r.used.sum(),within_one_pct=100*(r.within/r.used).mean(),rms=np.sqrt(r.sse/r.used).mean(),
           slope=b.mean(),median_slope=b.median() if b.count() else np.nan,slope_people=b.count(),**z.mean().to_dict()))
        if len(r)<2:continue
        for mode in ['ordinary','omitted','oldest','always','pooled']:
            gain=z[mode]-z.pending
            primary=ds=='Stieger' and phase=='later' and (state,mode) in [('partial','ordinary'),('full','always')]
            tests.append(dict(**stats,control=mode,primary=primary,exact=signflip(gain) if ds=='Wang' else np.nan,
                     **describe(gain)))
    test=pd.DataFrame(tests)
    assert test.primary.sum()==8
    test.loc[test.primary,'holm']=holm(test.loc[test.primary,'p'])
    return dict(coverage=coverage,accuracy=pd.DataFrame(scores),changes=test)

def run(base,dest,threads):
    names=[v for v in jobs(base) if v[1] in ['Stieger','Wang']]
    with ProcessPoolExecutor(max_workers=threads) as pool:t=pd.concat(pool.map(collect,names),ignore_index=True)
    out=summarize(t)
    dest.mkdir(exist_ok=True,parents=True)
    for k,v in out.items():v.to_csv(dest/(k+'.csv'),index=False)
    print(out['accuracy'].query("state in ['partial','full'] and (state=='partial' or phase=='later')").round(5).to_string(index=False))
    print(out['changes'].query("primary or (dataset=='Wang' and phase=='later' and state=='partial' and control=='ordinary')")[
                ['dataset','axis','state','control','n','estimate','lo','hi','positive','exact','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
