"""S168. Forecast the currently displayed second command from the device observation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from direct_blocks import stieger
from transfer_audit import extract,jobs
from stats_common import describe,holm
from paired_feedback import Reader,native,votes

def complete_records(root,ds,p):
    if ds=='Stieger':
        for b in stieger(root/'Stieger-Direct/s119',p):
            a=b.active
            if a.dim>1:continue
            assert np.array_equal(np.nonzero(a.run==1)[0],np.arange(25))
            yield b.axis,[w[:,0] for w in a.x[:25]],[v[:,0] for v in b.positions[:25]],750,54.6,a.command[:25]-1,b.actual[:25],151
    else:
        path,=list((root/'Shin-Original/shin').glob('*.zip'))
        seen=set()
        for job in jobs(path,[p]):
            if job[3] in seen:continue
            seen.add(job[3])
            _,_,_,d,x,L,T,start,_=extract(job)
            if start[1]:continue
            yield 'Shin',x,d.positions,L,2047.5*.128/T,d.command-1,d.edge,47

def trajectories(root,ds,p):
    for row in complete_records(root,ds,p):yield row[:6]

def streams(root,ds,p):
    for a,x,v,L,s,y in trajectories(root,ds,p):
        yield a,x,np.array([q[0] for q in v]),L,s,y

def generate(x,d,L,step,anchor):
    r=Reader(x[:2],L,step)
    for j in range(1,len(x)//2):
        i=2*j
        masks,tilt=r.observe(x[i],d[i],x[i+1][0],d[i+1])
        direct=int(-np.sign(x[i].mean()))
        yield j,direct,{k:(votes(mask,tilt,anchor),mask) for k,mask in masks.items()}
        r.finish(x[i+1])

def grade(axis,x,d,L,step,y):
    assert len(x)==len(d)==len(y) and np.isin(y,[0,1]).all()
    preds=list(generate(x,d,L,step,int(y[0])))
    bad=np.cumsum(y[:len(y)//2*2:2]==y[1::2])
    size=np.array(list(map(len,x)))
    for j,direct,views in preds:
        i=2*j
        code=sum(int(k!=y[0])<<c for c,k in enumerate(y[2:i+1:2]))
        occ=np.bincount(y[:i+1].astype(int),weights=size[:i+1],minlength=2)
        phase=['neither','one','both'][np.sum(occ>=L)]
        tag=dict(axis=axis,pair=j+1,phase=phase,n=1,off_grid=int(abs(d[i+1]-np.rint(d[i+1]))>=1.e-6),
                 violation=int(y[i]==y[i+1]),prior_bad=bad[j],tail=int(len(y)%2 and j==len(preds)))
        target=1-2*int(y[i+1])
        score=lambda v:.5*(1+v*target)
        for k,((hard,mode,weak),m) in views.items():
            n=int(m.sum());present=bool(m[code] and not bad[j])
            if present and hard:assert target==hard
            yield dict(**tag,method=k,candidates=n,empty=int(not n),present=int(present),single=int(n==1),
              hard=score(hard),mode=score(mode),weak=score(weak),direct=score(direct),
              forced=int(bool(hard)),wrong=int(hard==-target),contradiction=int(n>0 and not present))

def unit(job):
    root,ds,p=job
    return [dict(person=p,run=idx,**v) for idx,stream in enumerate(streams(root,ds,p))
            for v in grade(*stream)]
def summary(t,keys):
    g=t.groupby(keys)
    z=g[['n','tail','violation','off_grid','empty','single','forced','wrong','present','contradiction']].sum()
    z['people']=g.person.nunique()
    z['runs']=g.apply(lambda v:len(v[['person','run']].drop_duplicates()),include_groups=False)
    z['median_paths']=g.candidates.median()
    q=t.groupby(keys+['person'])[['n','tail','hard','mode','weak','direct','forced']].sum()
    q['inclusive']=(q.hard+.5*(q.n+q['tail']))/(2*q.n+q['tail'])
    for k in ['hard','mode','weak','direct','forced']:q[k]=q[k]/q.n
    return z.join(q.drop(columns=['n','tail']).groupby(keys).mean().add_prefix('macro_'))

def summarize(t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    s=summary(t,['axis','method'])
    assert s.runs.unstack().eq(pd.Series(dict(LR=1196,UD=1196,Shin=83)),axis=0).all().all()
    s.to_csv(dest/'main.csv')
    p=t[t.method=='open']
    summary(p,['axis','phase']).to_csv(dest/'occupancy.csv')
    summary(p,['axis','pair']).to_csv(dest/'pairs.csv')
    e=[]
    for a,g in t.groupby('axis'):
        z=g.groupby(['person','method'])[['hard','weak','direct']].mean().unstack()
        for k,x in dict(uniform=z.hard.open-.5,accumulation=z.hard.open-z.hard.current,
                        tilt=z.weak.open-z.direct.open).items():
            e.append(dict(axis=a,test=k,**describe(x)))
    e=pd.DataFrame(e);e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    print(s.round(5).to_string());print(e[['axis','test','estimate','lo','hi','holm','sign_holm']].to_string(index=False))

def run(root,log,dest,workers):
    native()
    jobs=[(root,ds,p) for ds,n in [('Stieger',62),('Shin',10)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame(sum(pool.map(unit,jobs),[]))
    log.mkdir(exist_ok=True,parents=True);t.to_csv(log/'forecasts.csv',index=False)
    summarize(t,dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
