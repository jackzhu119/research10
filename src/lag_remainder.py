"""S384. Observing only the mean for each stimulus. No onset input to predictor."""
import sys
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from bag_boundary import (LAG,BASE,LCD,load_records,blocks,preprocess,aggregate,
                          origin,argprob,idx,interval,tab)

OUT=BASE/'s384out'


def smooth(d):
    v=np.hanning(d)
    return v/np.linalg.norm(v)


def filter_mean(a,win):
    return fftconvolve(a,win[None,:,None],mode='valid',axes=1)


def energy(t,d,w):
    # Fine-grid coefficients of a linear functional at any valid time u.
    kernel=np.zeros(t[-1]+d+1)
    np.add.at(kernel,t,1.)
    np.add.at(kernel,t+d,-1.)
    ideal=np.zeros_like(kernel);ideal[0]=1;ideal[-1]=-1
    resid=kernel-ideal
    v=np.convolve(resid,w)
    b=np.convolve(ideal,w)
    return v@v/(b@b)


def assess(views,g,f,rep):
    d=LAG[g]
    w=smooth(d)
    res=[]
    for kind,a in views.items():
        for variant,b in [('original',a),('taper',filter_mean(a,w))]:
            score=argprob(origin(b,d));end=argprob(origin(b[:,::-1],d))
            res.append(dict(g=g,key=f.stream,person=f.person,view=kind,rep=rep,method=variant,
                origin=score[f.digits[0]-1],command=score[f.cue-1],end=end[f.digits[-1]-1],
                end_command=end[f.cue-1],ch=f.k))
    return res


def run(g,op,data):
    rows=[];profiles=[]
    d=LAG[g]
    w=smooth(d)
    rng=np.random.default_rng(38400+list(LAG).index(g))
    for f in blocks(data,g,'Q'):
        if op=='real':
            with np.load(BASE/'s383features'/g/(f.stream+'.npz'))as a:
                b=preprocess(a['sums'])
            rows.extend(assess({'real':b},g,f,0))
        elif op=='null':
            t=np.asarray(f.ticks)-f.ticks[0]
            ids=np.array(f.digits)-1
            profiles.append(dict(g=g,key=f.stream,person=f.person,raw=energy(t,d,np.ones(1)),taper=energy(t,d,w)))
            for j in range(4):
                x=rng.standard_normal((t[-1]+400,31))
                a=preprocess(aggregate(x,t,ids))
                z=preprocess(rng.standard_normal((f.k,400,31))*np.sqrt(10))
                rows.extend(assess({'recorded':a,'disjoint':z},g,f,j))
        else:raise ValueError(op)
    OUT.mkdir(exist_ok=True,parents=True)
    if profiles:pd.DataFrame(profiles).to_csv(OUT/('energy_'+g+'.csv'),index=False)
    z=pd.DataFrame(rows);z.to_csv(OUT/(op+'_'+g+'.csv'),index=False)
    print(g,z.groupby(['view','method'])[['origin','command','end']].mean().round(4),flush=True)


def summary(which):
    df=pd.concat([pd.read_csv(OUT/(t+'_'+g+'.csv')) for g in LAG for t in which],ignore_index=True)
    a=[];e=[];deltas=[]
    if 'null' in which:
        for g in LAG:
            d=pd.read_csv(OUT/('energy_'+g+'.csv'))
            e.append(dict(g=g,n=len(d),mean_raw=d.raw.mean(),mean_taper=d.taper.mean(),
                        median_raw=d.raw.median(),median_taper=d.taper.median(),
                        improved=int((d.taper<d.raw).sum())))
        tab(384,'remainder_energy',e)
    for g in [*LAG,'LCD']:
        u=df[df.g.isin(LCD) if g=='LCD' else df.g==g]
        for name,z in u.groupby('view'):
            for stat in ['origin','command','end','end_command']:
                p=z.pivot_table(index=['g','person'],columns=['method'],values=stat)
                ii=idx(g,p.index.get_level_values('g'),seed=384)
                for method in p:
                    a.append(dict(g=g,view=name,statistic=stat,method=method,persons=len(p),
                                   blocks=z.key.nunique(),**interval(p[method].to_numpy(),ii)))
                deltas.append(dict(g=g,view=name,statistic=stat,contrast='taper_minus_original',
                                   **interval((p.taper-p.original).to_numpy(),ii)))
    tab(384,'estimate',a);tab(384,'contrasts',deltas)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='summary':summary(sys.argv[2:] or ['null','real'])
    else:
        data=load_records(BASE/'s281')
        for g in sys.argv[2:]:run(g,op,data)
