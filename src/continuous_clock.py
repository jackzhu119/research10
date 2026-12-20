"""Transfer a discovered stop-derived operator to fresh continuous control recordings."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys,json
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from continuous_source import ROOT,userfile,CONTACTS,LABELS
from stieger_eeg import digest
from learned_laws import stieger
from stats_common import describe,holm
from functools import lru_cache
from dataclasses import dataclass

@dataclass
class Stream:
    amp:np.ndarray
    cursor:np.ndarray
    goal:np.ndarray
    starts:np.ndarray
    stops:np.ndarray
    octave:np.ndarray
    rms:np.ndarray

def read(base,row):
    f=userfile(base,row.source)
    info=json.loads(f.with_suffix('.json').read_text())
    assert info['sha256']==row.sha256 and digest(f)==info['derived']
    with np.load(f) as q:
        assert q['channels'].tolist()==LABELS and q['first']==3
        amp=np.full((row.frames,len(LABELS)),np.nan)
        amp[3:]=q['amp']
        rms=np.full((row.frames,3),np.nan);rms[3:]=q['rms']
        octaves=np.full((row.frames,3,2),np.nan);octaves[3:]=q['octave']
        return Stream(amp,q['cursor'],q['goal'],q['starts'],q['stops'],octaves,rms)

def manifest():
    x=pd.read_csv(ROOT/'results/S58/source/source.csv')
    assert x.match.all() and len(x)==650
    return x

@lru_cache(maxsize=1)
def mapping():
    a=stieger().w
    # Octave and RMS controls are available on the central pair and CZ only.
    assert not np.any(np.delete(a,CONTACTS,axis=1))
    return a

def standard(x):
    z=x-x.mean(axis=0)
    s=np.sqrt((z*z).sum(axis=0))
    return np.divide(z,s,where=s>0,out=np.zeros_like(z)),s==0

def centered_ranks(x):
    if not np.isfinite(x).all():raise ValueError('Invalid correlation support')
    return standard(rankdata(x,axis=0))

def group(visit,mode):
    if visit==1:return mode if mode in ['Chance','Click'] else 'Other'
    return ('Virtual' if visit<=3 else ('Arm' if visit==4 else 'Cup'))+('Rest' if mode=='Chance' else '')

def readout(pos,t):
    return pos[t]-pos[t-1],pos[t]-2*pos[t-1]+pos[t-2]

def projection(a):
    return a.amp@mapping().T

def support(s,e,lags):
    # At t=s+3 the first complete amplitude using only samples of this trial exists.
    t=np.arange(s+max(2,4+max(lags)),e+min(0,min(lags)))
    assert len(t)>0 and t.min()-max(lags)-4>=s and t.max()-min(lags)<e
    return t

def pilot(base,table):
    rows=[]
    q=table[(table.person<=2)&(table['mode']=='Click')&(table.run==1)]
    assert len(q)==2 and q.visit.eq(1).all()
    for item in q.itertuples():
        a=read(base,item)
        u=projection(a)
        lags=np.arange(-25,26)
        for s,e in zip(a.starts,a.stops,strict=True):
            t=support(s,e,lags)
            _,delta=readout(a.cursor,t)
            d=t[:,None]-lags
            y=centered_ranks(delta)[0]
            x=centered_ranks(u[d]-u[d-1])[0]
            r=np.einsum('ni,nji->ji',y,x)
            for lag,p in zip(lags,r,strict=True):rows.append(dict(lag=lag,x=p[0],y=p[1]))
    z=pd.DataFrame(rows).groupby('lag').mean()
    z['both']=z.mean(1);z['candidate']=z.index.isin(range(6))
    chosen=z[z.candidate].both.idxmax()
    z['selected']=z.index==chosen
    return int(chosen),z

def synchronization(a,s,e,lag):
    t=support(s,e,[lag-25,lag,lag+25])
    v,acc=readout(a.cursor,t)
    z=t-lag
    W=mapping()
    u=a.amp@W.T
    h=W[:,CONTACTS].T
    stack=np.concatenate([u,a.octave[:,:,0]@h,a.octave[:,:,1]@h,a.rms@h],axis=1)
    current=stack[z]-stack[z-1]
    data=np.column_stack([acc,current,u[z-25]-u[z-26],u[z+25]-u[z+24],v,u[z]])
    r,bad=centered_ranks(data)
    col=lambda i:(r[:,:2]*r[:,i:i+2]).sum(0)
    now=col(2);past=col(10);future=col(12)
    rho=(r[:,14:16]*r[:,16:18]).sum(0)
    cross=(r[:,:2]*r[:,2:4][:,::-1]).sum(0)
    g=a.goal[t-1]-a.cursor[t-1]
    den=np.linalg.norm(v,axis=1)*np.linalg.norm(g,axis=1)
    cosine=np.divide((v*g).sum(1),den,out=np.zeros(len(t)),where=den>0)
    return [dict(axis='xy'[j],ticks=len(t),bad=int(bad[j] or bad[j+2]),constant_columns=int(bad.sum()),
                 matched=now[j],past=past[j],future=future[j],concentration=now[j]-(past[j]+future[j])/2,
                 raw_velocity=rho[j],crossed=cross[j],band6=col(4)[j],band24=col(6)[j],rms=col(8)[j],
                 target_alignment=cosine.mean(),zero_motion=(den==0).mean()) for j in (0,1)]

def worker(job):
    base,record,lag=job
    from types import SimpleNamespace
    meta=SimpleNamespace(**record)
    a=read(base,meta)
    rows=[]
    for s,e in zip(a.starts,a.stops,strict=True):
        rows.extend(dict(person=meta.person,visit=meta.visit,mode=meta.mode,run=meta.run,
            group=group(meta.visit,meta.mode),sample='pilot_people' if meta.person<=2 else 'held',**r)
            for r in synchronization(a,s,e,lag))
    return rows

def signflip(x):
    a=np.asarray(x)
    vals=np.array(list(product([-1.,1.],repeat=len(a))))@a
    return np.mean(np.abs(vals)>=abs(a.sum())-1.e-12)

def score(d):
    labels=['concentration','matched','past','future','raw_velocity','crossed','band6','band24','rms','target_alignment','zero_motion']
    summaries=[];changes=[]
    for sample,h in d.groupby('sample'):
        t=h.groupby(['person','visit','mode','group','axis'])[labels].mean().reset_index()
        for keys,g in [(('visit','mode','axis'),t),(('visit','mode'),t),(('group',),t)]:
            x=g.groupby([*keys,'person'])[labels].mean().reset_index()
            for k,p in x.groupby(list(keys)):
                summaries.append(dict(sample=sample,**dict(zip(keys,k if isinstance(k,tuple) else (k,))),people=len(p),**p[labels].mean()))
        if sample=='held':
            by=t.groupby(['person','group'])[labels].mean()
            for metric in ['concentration','target_alignment','matched','raw_velocity']:
                pivot=by[metric].unstack()
                for profile,control in [('Click',None),('Chance',None),('Click','Other'),('Click','Virtual'),('Chance','VirtualRest')]:
                    val=pivot[profile];baseline=pivot[control] if control else val*0
                    diff=(val-baseline).values
                    assert len(diff)==8
                    changes.append(dict(metric=metric,condition=profile,control=control or 'zero',primary=metric=='concentration',
                          observed=val.mean(),comparator=baseline.mean(),exact=signflip(diff),**describe(diff)))
    res=pd.DataFrame(changes)
    assert res.primary.sum()==5
    res.loc[res.primary,'holm_exact']=holm(res.loc[res.primary,'exact'])
    return pd.DataFrame(summaries),res

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    table=manifest()
    lag,cal=pilot(base,table)
    cal.to_csv(dest/'clock.csv')
    print(cal[cal.candidate].round(4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[(base,row,lag) for row in table.to_dict('records')]
        d=pd.DataFrame([r for rows in pool.map(worker,jobs,chunksize=5) for r in rows])
    assert len(d)==6500
    summaries,res=score(d)
    coverage=d.groupby(['sample','visit','mode','axis']).agg(people=('person','nunique'),trials=('run','size'),
             ticks=('ticks','sum'),bad=('bad','sum'),constant_columns=('constant_columns','sum'))
    for name,data in [('summaries',summaries),('tests',res),('support',coverage.reset_index())]:
        data.to_csv(dest/(name+'.csv'),index=False)
    print(summaries[(summaries['sample']=='held')&summaries.group.notna()].drop(columns=['visit','mode','axis']).round(4).to_string(index=False))
    print(res[res.primary][['condition','control','estimate','lo','hi','positive','exact','holm_exact']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
