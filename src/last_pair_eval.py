"""S132. Score only after the solver has returned all valid assignments."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from direct_blocks import stieger
from transfer_audit import extract,jobs
from stats_common import describe,holm
from last_pair import solve,native

def shipments(root,ds,p):
    if ds=='Stieger':
        for b in stieger(root/'Stieger-Direct/s119',p):
            if b.active.dim>1:continue
            a=b.active
            assert np.array_equal(np.nonzero(a.run==1)[0],np.arange(25))
            yield b.axis,[w[:,0] for w in a.x[:25]],[v[:,0] for v in b.positions[23:25]],750,54.6,True,a.command[:25]-1
    else:
        path,=list((root/'Shin-Original/shin').glob('*.zip'))
        seen=set()
        for job in jobs(path,[p]):
            if job[3] in seen:continue
            seen.add(job[3])
            _,key,_,d,x,L,T,start,_=extract(job)
            if start[1]:continue
            yield 'Shin',x,d.positions[-2:],L,2047.5*.128/T,False,d.command-1

def diagnostics(x,y,L):
    n=len(y)-2
    assert set(y)<={0,1} and len(x)==len(y)
    age=np.bincount(y[:n].astype(int),weights=list(map(len,x[:n])),minlength=2)
    phase=['neither','one','both'][np.count_nonzero(age>=L)]
    code=sum(int(i!=y[n])<<j for j,i in enumerate(y[:n]))
    return n,phase,code

def grade(code,n,mask,answers):
    values=[]
    for flag,key in enumerate(['before','after','joint'],1):
        count,forced,value=answers[key]
        ok=int((mask&flag)==flag)
        correct=forced&~(value^code)
        assert not (ok and (not count or forced!=correct))
        if key=='before':assert not forced and count%2==0
        lags=[n-k for k in range(n) if (forced>>k)&1]
        values.append(dict(view=key,records=1,history=n,candidates=count,empty=int(not count),covered=ok,
                       singleton=int(count==1),wrong_unique=int(count==1 and not ok),forced=forced.bit_count(),
                       correct=correct.bit_count(),wrong=forced.bit_count()-correct.bit_count(),any_forced=int(bool(forced)),
                       nearest=min(lags,default=np.nan),farthest=max(lags,default=np.nan),
                       **{f'lag{a}':int(bool(correct&(1<<(n-a)))) for a in range(1,n+1)}))
    return values

def unit(job):
    root,ds,p=job
    result=[]
    for axis,x,obs,L,step,interp,y in shipments(root,ds,p):
        answers,m,nodes=solve(x,obs,L,step,interp)
        n,phase,code=diagnostics(x,y,L)
        t=grade(code,n,m[code],answers)
        result.extend([dict(key=axis,person=p,phase=phase,leaves=nodes,**r) for r in t])
    return result

def grouped(t,keys):
    g=t.groupby(keys)
    s=g[['records','history','empty','covered','singleton','wrong_unique','forced','correct','wrong','any_forced']].sum()
    s['people']=g.person.nunique()
    s['mean_trials']=g.correct.mean();s['median_trials']=g.correct.median()
    for a in ['nearest','farthest','candidates']:s['median_'+a]=g[a].median()
    s['p90_candidates']=g.candidates.quantile(.90);s['max_candidates']=g.candidates.max()
    return s

def summarize(t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    s=grouped(t,['key','view'])
    assert s.records.unstack().eq(pd.Series(dict(LR=1196,UD=1196,Shin=83)),axis=0).all().all()
    s.to_csv(dest/'orientation.csv')
    grouped(t,['key','phase','view']).to_csv(dest/'occupancy.csv')
    k=t.melt(id_vars=['key','view'],value_vars=[c for c in t if c.startswith('lag')]).dropna()
    k['lag']=k.variable.str[3:].astype(int)
    k.groupby(['key','view','lag']).value.agg(['size','sum','mean']).to_csv(dest/'lag.csv')
    z=t.groupby(['key','person','view']).correct.mean().unstack()
    effects=pd.DataFrame([dict(key=key,**describe(q.joint-q.after)) for key,q in z.groupby(level=0)])
    effects['holm']=holm(effects.p)
    effects.to_csv(dest/'effects.csv',index=False)
    print(s.round(2).to_string());print(effects.to_string(index=False))

def tasks(root):
    return [(root,ds,p) for ds,n in [('Stieger',62),('Shin',10)] for p in range(1,n+1)]
def run(root,dest,workers):
    native()
    with ProcessPoolExecutor(workers) as pool:
        frames=list(pool.map(unit,tasks(root)))
    summarize(pd.DataFrame(sum(frames,[])),dest)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
