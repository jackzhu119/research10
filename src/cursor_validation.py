"""S83. Freeze the observation operator; measure agreements on a common clock."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from cursor import binding,render
from occupancy import rolling
from startup_moments import location_scale
from exit_balance import canonical,paths
from repr_blocks import READERS
from stats_common import describe,holm

MODES=['free','bounded','rendered','ordinary','reversed']
KEY=['axis','phase','support']
def evaluate(a,j,truth,mu,sd,count,axis):
    size=(count>0).sum(1)
    kind=np.take(['empty','single','both'],size)
    time=np.where(a.run==1,'first','later')
    valid=np.isfinite(sd).all(1)
    n=a.n[valid]
    z=dict(axis=axis,phase=time,support=kind,events=np.ones(len(time),int),eligible=valid.astype(int),nominal=a.n)
    if not len(n):return pd.DataFrame(z)
    starts=np.r_[0,n.cumsum()[:-1]]
    ix=np.repeat(np.arange(len(n)),n)
    y=truth[np.repeat(valid,a.n)]
    raw=np.concatenate([u[:,j] for u,q in zip(a.x,valid,strict=True) if q])
    v=(raw[:,None]-mu[valid][ix])*54.6/sd[valid][ix]
    base,correct=v.T
    reverse=correct[2*starts[ix]+n[ix]-1-np.arange(len(ix))]
    movement,values,ahead=render(correct,n)
    obs=dict(free=np.floor(2047.5+np.cumsum(correct)-np.r_[0.,correct.cumsum()][starts[ix]]),
             bounded=movement,rendered=values,ordinary=render(base,n)[1],reversed=render(reverse,n)[1])
    def store(k,trial):
        z[k]=np.zeros(len(a.n),dtype=trial.dtype)
        z[k][valid]=trial
    def score(k,series):store(k,np.add.reduceat(series,starts))
    finite=np.isfinite(y)
    score('observed',finite);score('missing',~finite)
    score('interpolated',ahead>0);score('future_ticks',np.maximum(ahead,0))
    store('max_ticks',np.maximum.reduceat(np.maximum(ahead,0),starts))
    score('disagreement',np.isfinite(values)&(abs(values-movement)>1.e-6))
    for mode,u in obs.items():
        common=finite&np.isfinite(u)
        e=abs(y-u)
        exact=common&(e<=1.e-6)
        missing=~finite&~np.isfinite(u)
        score(mode+'_match',exact);score(mode+'_missing',missing)
        score(mode+'_within',common&(e<1.))
        score(mode+'_common',common);score(mode+'_error',np.where(common,e,0.))
        store(mode+'_complete',np.logical_and.reduceat(exact|missing,starts).astype(int))
    return pd.DataFrame(z)
def block(base,b):
    rep,rule=canonical(b);a=b.project(rep)
    p=np.concatenate([q[1:] for q in paths(base,b,True)])+2047.5
    mom,count=rolling(a,rule)
    mu,sd=location_scale(mom[:,:,:2])
    return [evaluate(a,j,p[:,j],mu[:,j],sd[:,j],count[:,j],['2X','2Y'][j] if a.dim==2 else b.axis)
            for j in range(a.dim)]

def collect(job):
    base,p=job
    t=pd.concat((v for b in READERS['Stieger'](base,p) for v in block(base,b)),ignore_index=True)
    t['person']=p
    return t.groupby(['person',*KEY]).agg({k:('max' if k=='max_ticks' else 'sum') for k in t if k not in KEY+['person']}).reset_index()

def summarize(t):
    coverage=[];scores=[];tests=[]
    for key,z in t.groupby(KEY):
        tags=dict(zip(KEY,key))
        a=z.sum(numeric_only=True)
        coverage.append(dict(**tags,people=len(z),events=a.events,eligible=a.eligible,nominal=a.nominal,
             measured=a.observed,missing=a.missing,interpolated=a.interpolated,changed=a.disagreement,
             mean_lookahead_ms=40*a.future_ticks/a.interpolated if a.interpolated else None,
             max_lookahead_ms=40*int(z.max_ticks.max())))
        d=z[z.observed>0];values={}
        if not len(d):continue
        for mode in MODES:
            u=d[mode+'_match']/d.observed
            values[mode]=100*u
            complete=d[mode+'_complete']/d.eligible
            common=d[mode+'_common'];overlap=d[mode+'_missing']
            scores.append(dict(**tags,model=mode,people=len(d),exact_pct=100*u.mean(),median_pct=100*u.median(),
                within_one_pct=100*(d[mode+'_within']/d.observed).mean(),whole_axis_trial_pct=100*complete.mean(),
                measured=a.observed,matches=a[mode+'_match'],common=common.sum(),mae=(d[mode+'_error']/common).mean(),
                missing=a.missing,correct_missing=overlap.sum(),missing_recall=overlap.sum()/a.missing if a.missing else np.nan,
                present_recall=common.sum()/a.observed))
        if len(d)<2:continue
        for label,x in values.items():
            if label=='rendered':continue
            main=tags['phase']=='later' and tags['support']=='both' and label in ('bounded','ordinary')
            tests.append(dict(**tags,against=label,primary=main,**describe(values['rendered']-x)))
    test=pd.DataFrame(tests)
    assert test.primary.sum()==8
    test.loc[test.primary,'holm']=holm(test.loc[test.primary,'p'])
    return dict(coverage=pd.DataFrame(coverage),scores=pd.DataFrame(scores),changes=test)

def run(base,dest,threads):
    binding()
    with ProcessPoolExecutor(max_workers=threads) as pool:t=pd.concat(pool.map(collect,[(base,j) for j in range(1,63)]),ignore_index=True)
    out=summarize(t)
    dest.mkdir(exist_ok=True,parents=True)
    for k,v in out.items():v.to_csv(dest/(k+'.csv'),index=False)
    print(out['coverage'].query("support=='both'").to_string(index=False))
    print(out['scores'].query("phase=='later' and support=='both'").round(5).to_string(index=False))
    print(out['changes'].query("primary")[['axis','against','n','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
