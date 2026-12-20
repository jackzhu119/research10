"""S71. Compare fixed BCI2000 amplitude conventions separately by task."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from velocity_features import read,source
from rekernel import burg
from continuous_clock import signflip
from stats_common import describe,holm
MODES=['none','mean','linear']
REPS=[f'{m}_{s}' for m in MODES for s in ('amplitude','power')]

def basis(wave,h):
    assert wave.shape==(2,h*40)
    if h<5:return np.empty((0,2,3))
    loc=40*np.arange(h-4)[:,None]+np.arange(2)*wave.shape[1]
    return np.stack([burg(wave,loc,m) for m in range(3)],axis=-1)

def projections(z,sign):
    def combine(a):return a[:,1]*sign-a[:,0]
    return np.stack([combine(np.sqrt(z)),combine(z)],axis=2).reshape(len(z),6)

def assess(y,x):
    ok=np.isfinite(y)
    q=y[ok];w=x[ok]
    if len(q)<5:return np.full((3,6),np.nan)
    q=q-q.mean();w=w-w.mean(0)
    cross=q@w;sx=(w*w).sum(0);sy=q@q
    gain=np.maximum(0,np.divide(cross,sx,out=np.zeros(6),where=sx>0))
    err=q[:,None]-w*gain
    rho=np.divide(cross,np.sqrt(sx*sy),out=np.zeros(6),where=sx*sy>0)
    return np.stack([np.sqrt((err*err).mean(0)),rho,gain])

def evaluate(wave,path,task):
    n=len(path);z=basis(wave,n)
    vel=np.diff(path[3:],axis=0)
    assert len(z)==len(vel)
    for j,ax in enumerate(['2X','2Y'] if task=='2D' else [task]):
        y=vel[:,j]
        if len(z)<5:out=np.full((3,6),np.nan)
        else:out=assess(y,projections(z,1 if ax in ('LR','2X') else -1))
        yield ax,np.isfinite(y).sum(),out

def worker(job):
    base,ds,p=job;storage={}
    def append(period,items):
        for a,k,u in items:storage.setdefault((period,a),[]).append((k,u))
    if ds=='Wang':
        s=pd.concat([source(False),source(True)])
        for r in s[s.person==p].itertuples():
            if r.run%3==1:continue
            period='screen' if r.run==0 else 'run'+str(1+(r.run-1)%3)
            for _,x,amp,pts in read(base,r):
                append(period,evaluate(x.T,pts,r.axis))
    else:
        for v in range(5,12):
            f=f'V{v:02d}/S{p:02d}.npz'
            if not (base/'central'/f).exists():continue
            with np.load(base/'central'/f) as q,np.load(base/'knots'/f) as m:
                keys=q['keys'];np.testing.assert_array_equal(keys,m['keys'])
                lap=q['lap'];points=(m['points']-.5)*4095
                for i,row in enumerate(keys):
                    n=row[6]//40;task=['LR','UD','2D'][row[1]-1]
                    xy=points[i,:n,0:1] if task=='LR' else points[i,:n,1:2] if task=='UD' else points[i,:n,:]
                    append('V5-7' if v<=7 else 'V8-11',evaluate(lap[i,:,4000:4000+40*n],xy,task))
    scores=[];support=[]
    for (period,axis),values in storage.items():
        info=dict(dataset=ds,person=p,period=period,axis=axis)
        k,u=zip(*values,strict=True)
        valid=np.array(k)>=5
        support.append(dict(**info,trials=len(k),supported=sum(valid),steps=np.array(k)[valid].sum()))
        arr=np.stack(u)[valid];assert np.isfinite(arr).all()
        for j,name in enumerate(REPS):
            z=arr[:,:,j]
            scores.append(dict(**info,model=name,rms=np.median(z[:,0]),rho=z[:,1].mean(),gain=np.median(z[:,2]),
                     nonpositive=np.mean(z[:,2]==0)))
    return scores,support

def run(base,dest,workers):
    inputs=[(base,ds,p) for ds,n in [('Wang',8),('Stieger',62)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:raw=list(pool.map(worker,inputs))
    scores,counts=(pd.DataFrame([r for g in a for r in g]) for a in zip(*raw,strict=True))
    keys=['dataset','period','axis']
    results=scores.groupby(keys+['model'])[['rms','rho','gain','nonpositive']].mean().reset_index()
    support=counts.groupby(keys).agg(people=('person','size'),trials=('trials','sum'),supported=('supported','sum'),steps=('steps','sum')).reset_index()
    tests=[]
    for k,d in scores.groupby(keys):
        q=d.pivot(index='person',columns='model',values='rms')
        x=q.mean_amplitude-q.linear_amplitude
        tests.append(dict(**dict(zip(keys,k,strict=True)),primary=k[:2]==('Wang','run3'),
                         exact=signflip(x) if k[0]=='Wang' else np.nan,**describe(x)))
    e=pd.DataFrame(tests);assert e.primary.sum()==4
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'exact'])
    dest.mkdir(exist_ok=True,parents=True)
    for name,d in dict(scores=results,support=support,tests=e).items():d.to_csv(dest/(name+'.csv'),index=False)
    print(support.to_string(index=False))
    print(results.pivot(index=keys,columns='model',values='rms').round(4).to_string())
    print(e.query('primary')[['axis','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
