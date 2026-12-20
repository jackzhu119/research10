"""S93. Pre-trial relaxed clocks. Outcome fields are added only after construction."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from physical_replay import replay
from contact_fast import native
from repr_blocks import stieger
from reachability import clocks,vertical
KEY=['axis','state','target']
FIELDS=['n','asked','reached','hit','late_clock','ambiguous_cap','proved_feasible','blocked','same',
        'faster_by_clip','straight_misses','violations','early_impossible','by_one_second','asked_blocked','blocked_hit',
        'replayed','replay_violations','earliest_observed','min_slack']

def calculate(b):
    s=replay(b)
    assert s.ready.all()
    size=(s.count[:,0]>0).sum(1)
    state=np.where(size==0,'empty',np.where(size==1,'one',np.where(s.count.min((1,2))<750,'partial','full')))
    if b.dim==2:
        assert np.array_equal(s.count[:,0],s.count[:,1])
        q=clocks(s.mu,s.sd,b.cap)
        lo,hi,plain=q.lower,q.upper,q.straight
        names=['right','left','up','down']
    else:
        lo=hi=plain=vertical(s.mu[:,0],s.sd[:,0],b.cap)
        names=['up','down']
    # Join to released events and S90 simulation, after all clocks are fixed.
    out=[]
    for j,tag in enumerate(names):
        lower=lo[:,j];upper=hi[:,j];straight=plain[:,j]
        sealed=lower>b.cap
        assigned=b.command==j+1;reached=b.actual==j+1
        hit=assigned&reached
        replayed=s.prediction[:,0]==j+1
        v=replayed&(s.prediction[:,1]<lower)
        out.append(pd.DataFrame(dict(**b.meta(),run=b.run,order=np.arange(len(b.n))+1,
          target=tag,state=state,lower=lower,upper=upper,straight=straight,n=1,asked=assigned,
          reached=reached,hit=hit,late_clock=(upper>b.cap),
          ambiguous_cap=(~sealed)&(upper>b.cap),proved_feasible=upper<=b.cap,
          blocked=sealed,same=lower==upper,faster_by_clip=upper<straight,
          straight_misses=reached&(b.n<straight),violations=reached&(b.n<lower),
          early_impossible=lower>25,by_one_second=upper<=25,asked_blocked=sealed&assigned,blocked_hit=sealed&hit,
          replayed=replayed,replay_violations=v,earliest_observed=np.where(reached,b.n,np.nan),
          min_slack=np.where(reached,b.n-lower,np.nan))))
    return out
def person(job):
    base,p,*correction=job
    return pd.concat([a for b in stieger(base,p,*correction) if b.axis!='LR' for a in calculate(b)],ignore_index=True)
def summary(t,key):
    z=t.groupby(key)
    w=z[FIELDS[:-2]].sum().join(z[FIELDS[-2:]].min())
    return w.join(z.lower.median().rename('med_lower')).join(z.upper.median().rename('med_upper')).reset_index()

def run(base,tmp,dest,j,correction=None):
    native()
    with ProcessPoolExecutor(max_workers=j) as pool:
        t=pd.concat(pool.map(person,[(base,p,correction) for p in range(1,63)]),ignore_index=True)
    assert len(t)==89700*6 and np.all(t.lower<=t.upper)
    t['session']=np.where(((t.person==35)&(t.visit==7))|((t.person==15)&(t.visit==2)),'two_exceptions','other')
    tmp.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'reach.csv.gz',index=False)
    scores=dict(overall=summary(t,KEY),exceptions=summary(t,['session','axis','target']))
    dist=t.groupby(KEY+['lower','upper'])[['n','reached','asked','violations','hit']].sum().reset_index()
    scores['bounds']=dist
    dest.mkdir(exist_ok=True,parents=True)
    for k,z in scores.items():z.to_csv(dest/(k+'.csv'),index=False)
    print(scores['overall'][['axis','state','target','n','asked_blocked','blocked','ambiguous_cap','same','faster_by_clip','straight_misses','violations','med_lower','min_slack']].to_string(index=False))
    print('replay contradictions',t.replay_violations.sum(),'observed contradictions',t.violations.sum())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
