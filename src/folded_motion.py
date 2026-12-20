"""An unsigned fourth angular harmonic for two-axis transfer."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
from continuous_clock import manifest,ROOT,LABELS,read,support,standard,group,signflip
from scalar_motion import normalized
from stats_common import describe,holm

def harmonic(pair):
    if pair.ndim!=2 or pair.shape[1]!=2:raise ValueError('Expected two columns')
    a,b=pair.T**2
    r2=(a+b)**2
    return np.divide(r2-8*a*b,r2,out=np.zeros(len(a)),where=r2!=0)

def standard_corr(x,y):
    return standard(x)[0]@standard(y)[0]

def pairings(x,absolute):
    q=harmonic(x);h=harmonic(absolute)
    radius=normalized(np.linalg.norm(x,axis=1))
    r=normalized(absolute[:,0])
    # Remove the best linear midrank-radius term from both, including intercept.
    def residual(v):
        c=v-v.mean()
        return c-radius*(radius@c)
    return np.array([-standard_corr(q,h),-standard_corr(residual(q),residual(r))])

def measure(x,absolute):
    out=np.stack([pairings(q,absolute) for q in x])
    return out[0],out[0]-out[1:].mean(0)

def record(item):
    base,meta,loc,lag=item
    a=read(base,SimpleNamespace(**meta))
    output=[]
    for s,e in zip(a.starts,a.stops,strict=True):
        t=support(s,e,[lag-25,lag,lag+25])
        y=a.cursor[t]-2*a.cursor[t-1]+a.cursor[t-2]
        absolute=np.sort(abs(y),axis=1)[:,::-1]
        u=a.amp[:,loc]
        x=[u[t-j]-u[t-j-1] for j in (lag,lag+25,lag-25)]
        raw,delta=measure(x,absolute)
        output.append(dict(person=meta['person'],group=group(meta['visit'],meta['mode']),visit=meta['visit'],
                 mode=meta['mode'],shape=delta[0],partial=delta[1],raw_shape=raw[0],raw_partial=raw[1],
                 stationary=(absolute[:,0]==0).mean()))
    return output

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    saved=pd.read_csv(ROOT/'results/S59/discovery.csv')
    loc=saved[(saved.split=='train')&(saved.timing=='aligned')].sites.item().split()
    idx=[LABELS.index(x) for x in loc]
    lag=pd.read_csv(ROOT/'results/S58/clock.csv').query('selected').lag.item()
    table=manifest()
    jobs=[(base,m,idx,lag) for m in table[table.person>=3].to_dict('records')]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        d=pd.DataFrame([r for rows in pool.map(record,jobs,chunksize=5) for r in rows])
    metrics=['shape','partial','raw_shape','raw_partial','stationary']
    tab=d.groupby(['person','group'])[metrics].mean()
    summary=tab.groupby('group').mean()
    for key in ('shape','partial'):
        summary[key+'_positive']=(tab[key]>0).groupby(level='group').sum()
    tests=[]
    for key in ('shape','partial'):
        t=tab[key].unstack()
        for name,control in [('Chance',None),('Click',None),('Click','Other'),('Chance','VirtualRest')]:
            value=t[name]-(t[control] if control else 0.)
            assert len(value)==8
            tests.append(dict(measure=key,profile=name,control=control or 'zero',primary=key=='shape',
                exact=signflip(value),**describe(value)))
    q=pd.DataFrame(tests);q.loc[q.primary,'holm']=holm(q.loc[q.primary,'exact'])
    summary.to_csv(dest/'summary.csv')
    q.to_csv(dest/'tests.csv',index=False)
    print(summary.round(5).to_string())
    print(q[['measure','profile','control','estimate','lo','hi','positive','exact','holm']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
