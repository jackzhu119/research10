"""Trace anonymous state paths, then compare timing-only with movement-only evidence."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from history_transfer import increments
from state_graph import Stream,graph,times,allowed,decide
from transfer_audit import extract
from shin_validation import jobs
from shin_source import source

def invariant(s,g):
    rng=np.random.default_rng(89)
    ids=list(s);rng.shuffle(ids)
    j=dict(zip(ids,rng.permutation(len(ids)).tolist()))
    q=graph({j[k]:s[k] for k in ids})
    for k in ids:
        a=sorted((tuple(j[l] for l in v.path),v.mode,v.state) for v in g[k])
        b=sorted((v.path,v.mode,v.state) for v in q[j[k]])
        assert a==b

def assess(s,hypotheses,observations):
    length=np.array(list(map(len,s.packets)))
    modes=[h.mode for h in hypotheses]
    validity=[];movement=[];ablation=[];reports=[]
    for h in hypotheses:
        ticks,sides,pars,early=times(s,h)
        v=allowed(ticks,length,s.truncated)
        validity.append(v)
        ablation.append(allowed(times(s,h,True)[0],length,s.truncated))
        a=np.array([increments(x,z,par,2047.5*.128/s.feedback)
                    for x,z,par in zip(s.packets,observations.positions,pars,strict=True)])
        movement.append(a[:,2]==0)
        reports.append((ticks,sides,a,early))
    n,mode,final=decide(modes,validity)
    j,other,alt=decide(modes,movement)
    _,_,supp=decide(modes,ablation)
    assert decide(modes*2,validity*2)==(n,mode,final)
    assert decide(modes*2,movement*2)==(j,other,alt)
    meta=dict(choices=len(modes),time_trial=n,time_decision=mode,time_final=final,
              motion_trial=j,motion_decision=other,motion_final=alt,suppressed=supp)
    tests=[]
    for method,ok,cut in [('time',validity,n),('motion',movement,j)]:
        if not cut:continue
        # If ancestry remains ambiguous compare the least favorable surviving candidate.
        surviving=np.flatnonzero(np.asarray(ok)[:,:cut].all(axis=1))
        vals=[reports[i] for i in surviving]
        ticks,sides,measure,early=map(np.array,zip(*vals,strict=True))
        assert np.all(early[0]==early)
        cutoff=np.arange(len(length))<cut
        for stage,mask in [('consumed',cutoff),('exposed',~cutoff&early[0]),('replaced',~cutoff&~early[0])]:
            if not mask.any():continue
            closed=mask&(observations.edge>=0)
            exact=(ticks==length)&(sides==observations.edge)
            tests.append(dict(source=method,stage=stage,survivors=len(surviving),events=mask.sum(),
              closed=closed.sum(),exact=exact[:,closed].all(0).sum(),
              correct=(sides[:,closed]==observations.edge[closed]).all(0).sum(),
              interior=int(measure[0,mask,0].sum()),violations=int(measure[:,mask,2].max(0).sum()),
              total_error=measure[:,mask,1].max(0).sum(),max_error=measure[:,mask,3].max()))
    return meta,tests

def person(job):
    path,p=job
    records={};names={};data={}
    for z in jobs(path,[p]):
        h=z[3]
        names.setdefault(h,[]).append(z[1])
        if h in data:continue
        _,_,_,d,x,m,T,start,end=extract(z)
        records[h]=d
        data[h]=Stream(m,T,start,d.command,x,d.edge[-1]<0)
    g=graph(data)
    invariant(data,g)
    out=[];tests=[]
    def aliases(k):return '|'.join(sorted(names[k]))
    for k in sorted(data,key=aliases):
        meta,test=assess(data[k],g[k],records[k])
        parents=sorted({aliases(v.path[-2]) for v in g[k] if len(v.path)>1})
        tag=dict(person=p,program=aliases(k),kind='linked' if data[k].initial[1]!=0 else 'cold')
        out.append(dict(**tag,parents=','.join(parents),parent_count=len(parents),truncated=data[k].truncated,
                    depth=max((len(h.path) for h in g[k]),default=0),**meta))
        tests.extend(dict(**tag,**z) for z in test)
    return out,tests
def run(folder,dest,j):
    path,_=source(folder)
    with ProcessPoolExecutor(max_workers=j) as pool:
        res=list(pool.map(person,[(path,p) for p in range(1,11)]))
    t,w=[pd.DataFrame(sum(part,[])) for part in zip(*res,strict=True)]
    assert len(t)==101
    s=w.groupby(['source','kind','stage']).agg(records=('person','size'),people=('person','nunique'),
       events=('events','sum'),closed=('closed','sum'),exact=('exact','sum'),correct=('correct','sum'),
       interior=('interior','sum'),violations=('violations','sum'),error=('total_error','sum'),worst=('max_error','max')).reset_index()
    s['mae']=s.error/s.interior.replace(0,np.nan)
    dest.mkdir(exist_ok=True,parents=True)
    for k,z in [('graph',t),('scores',s)]:z.to_csv(dest/(k+'.csv'),index=False)
    print(t.query("kind=='linked'")[['person','program','parents','choices','time_trial','time_final','motion_trial','motion_final','suppressed']].to_string(index=False))
    print(s.round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
