"""S87. Time support diagnostics under a fixed raw-signal projection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from long_kernel import native,streams,estimate
from repr_blocks import forenzo
from occupancy import rolling
from startup_moments import location_scale
from passage_interval import bounds,intersection
from clock_exit import Epochs
from stats_common import describe,holm
KEY=['axis','task','width','detrend','output']

def frame(b,x,rule=('carry','H',750)):
    active=Epochs(b.run,b.command,b.n,np.split(x[:,None],b.n.cumsum()[:-1]),0,1,b.cap)
    mom,count=rolling(active,rule)
    mu,sd=location_scale(mom[:,0,1])
    ix=np.flatnonzero((b.run>1)&(b.n<b.cap))
    assert count[ix].min()>0 and np.isfinite(sd[ix]).all()
    z=[(active.x[j][:,0]-mu[j])/sd[j] for j in ix]
    lo,hi,side=np.array([bounds(v) for v in z]).T
    terminal=np.array([int(1+(v[-1]<0)) for v in z])
    truth=b.actual[ix];assert (truth>0).all()
    h,n,c,k=intersection(np.c_[lo,hi],active.run[ix])
    return dict(events=len(ix),feasible=(lo<hi).sum(),correct=(side==truth).sum(),last_ok=(terminal==truth).sum(),
                within=h,across=c,pairs_within=n,pairs_across=k,lower=lo,upper=hi)
def rows(base,folder,p,widths):
    for b in forenzo(base,p):
        if b.dim!=1:continue
        raw=list(streams(folder,b))
        for width in widths:
            for det in [1,2]:
                f,w,check=estimate(raw,b.weights()[0],width,det)
                for form,y in [('amplitude',np.sqrt(f)),('power',f)]:
                    values=frame(b,y@w)
                    yield dict(axis=b.axis,task=b.task,width=width,detrend='mean' if det==1 else 'linear',
                               output=form,max_difference=check,**values)
def worker(job):
    base,folder,p,widths=job
    z=pd.DataFrame(rows(base,folder,p,widths))
    out=[]
    for k,q in z.groupby(KEY):
        assert len(q)==2
        agg=q.drop(columns=KEY+['lower','upper','max_difference']).sum()
        out.append(dict(zip(KEY,k),person=p,max_difference=q.max_difference.max(),**agg.to_dict(),
                        typical_lower=np.median(np.concatenate(q.lower.tolist())),
                        typical_upper=np.median(np.concatenate(q.upper.tolist()))))
    return pd.DataFrame(out)
def collect(base,folder,people,widths,j):
    for w in widths:native(w)
    with ProcessPoolExecutor(max_workers=j) as pool:
        t=pd.concat(pool.map(worker,[(base,folder,p,widths) for p in people]),ignore_index=True)
    assert (t.pairs_across>0).all()
    t=t.assign(possible_pct=100*t.feasible/t.events,within_pct=100*t.within/t.pairs_within,
               cross_pct=100*t.across/t.pairs_across,sign_pct=100*t.correct/t.events,
               final_increment_pct=100*t.last_ok/t.events)
    return t
def aggregate(t):
    s=t.groupby(KEY).agg(people=('person','size'),trials=('events','sum'),witness=('max_difference','max'),
            pairs=('pairs_across','sum'),possible_pct=('possible_pct','mean'),within_pct=('within_pct','mean'),
            cross_pct=('cross_pct','mean'),sign_pct=('sign_pct','mean'),final_step_pct=('final_increment_pct','mean'),
            lower=('typical_lower','median'),upper=('typical_upper','median')).reset_index()
    return s
def pilot(base,folder,dest,j):
    t=collect(base,folder,range(1,5),[160,480,500,520],j)
    s=aggregate(t)
    dest.mkdir(exist_ok=True,parents=True)
    s.to_csv(dest/'development.csv',index=False)
    print(s.query("output=='amplitude'").pivot(index=['axis','task'],columns=['width','detrend'],values='cross_pct').round(3).to_string())
    print(s.loc[s.groupby(['axis','task']).cross_pct.idxmax()].round(3).to_string(index=False))
if __name__=='__main__':pilot(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
