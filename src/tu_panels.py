"""S295b. Physical-only occurrence alignment. No selected labels in this module."""
from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from tu_windows import SITES16,ITEMS
from support_fit import Panel
from choice_support import centered
from panel_native import ROOT
COUNT={'PASS':10,'AMUSE':21,'RSVP':12,'Center':13}

def folders(base,tag):
    p=sorted((base/'s295features').glob(tag+'-*'))
    released=[0,1,3,4,6,7,8,9,10,11]if tag=='PASS'else range(COUNT[tag])
    assert len(p)==COUNT[tag] and all(f.name==tag+f'-{i:02}'for i,f in zip(released,p,strict=True))
    return p

def align(idx,stim,ticks,complete,k):
    """No temporal-cut tuning. Exclude physical conflicts from the primary."""
    q=[]
    seen=np.zeros(len(idx),bool)
    for t in np.unique(idx):
        a=np.flatnonzero(idx==t)
        assert not seen[a].any()
        seen[a]=True
        v=[a[stim[a]==j]for j in range(k)]
        assert sum(map(len,v))==len(a)
        ok=np.all(complete[a])and len(np.unique(ticks[a]))==len(a)and min(map(len,v))>0
        q.append((int(t),v,bool(ok)))
    assert seen.all()
    return q
def features(a,n,view):
    y=a[view][:,:,:n].astype(float)
    y-=y.mean(-1,keepdims=True)
    return y.reshape(len(y),-1)
def read(path,stage,n=8,pre=False):
    k=ITEMS[path.name.split('-')[0]]
    with np.load(path/f'view{stage}.npz',allow_pickle=False)as z:
        assert list(z['channels'][:16])==SITES16 and n in (8,16)
        if set(z.files)&{'answers','target','symbol','labels','y','choice'}:raise ValueError('outcome in features')
        t=z['ticks'];hz=int(z['rate'])
        a=align(z['trial'],z['physical'],t,z['complete_pre']&z['complete_post'],k)
        post=features(z,n,'post')
        negative=features(z,n,'pre')if pre else None
    return a,post,negative,t,hz
def training(path,n=8):
    a,x,_,t,hz=read(path,0,n)
    q=[(r,v)for r,v,good in a if good and min(map(len,v))>=7]
    if len(q)<2:raise ValueError(f'no physical calibration panel for {path.name}')
    m=min(len(v0)for _,v in q for v0 in v)
    ix=np.stack([[h[:m]for h in v]for _,v in q])
    # Trials and positions are allowed to be unbalanced. Need exact
    # unique physical samples, then inspect the full interval overlaps.
    assert len(np.unique(ix))==ix.size
    plus=int(np.ceil(.75*hz));minus=int(np.floor(.1*hz))
    # Bins use ceiling for the lower edge, also for negative offsets.
    # An onset at least this many samples later shares no raw sample.
    width=plus+minus
    panel=Panel((x[ix],),tuple(r for r,_ in q),(t[ix],))
    return panel,width,hz,len(a)
def online(path,n=8):
    a,x,b,t,hz=read(path,1,n,True)
    q=[(r,v)for r,v,ok in a if ok]
    if not len(q):raise ValueError('no physical online episodes')
    def means(z):return np.stack([[z[h].mean(0)for h in v]for r,v in q])
    return np.array([r for r,v in q]),means(x),means(b)
def safe_indices(t,span):
    # Includes any cross-trial overlaps. No assumptions about block lengths.
    r=t.shape[-1]
    u=np.sort(t.reshape(-1,r),axis=0)
    ok=np.eye(r,dtype=bool)
    delta=np.full((r,r),np.inf)
    for a,b in combinations(range(r),2):
        m=u[:,a];v=u[:,b]
        j=np.searchsorted(v,m)
        dist=np.minimum(abs(m-v[np.minimum(j,len(v)-1)]),abs(m-v[np.maximum(j-1,0)])).min()
        ok[a,b]=ok[b,a]=dist>=span and b-a>=2
        delta[a,b]=delta[b,a]=dist
    live=[a for a in range(2,r)if ok[0,a]]
    if len(live)<3:raise ValueError('too few scale-disjoint repeats')
    def take(k):
        z=[s for s in combinations(live,k)if all(ok[i,j]for i,j in combinations(s,2))]
        return np.array(z,dtype=int).reshape(-1,k)
    i,j=take(2),take(3)
    if not len(j):raise ValueError('no separated triple')
    min_used=min(np.min(delta[i[:,0],i[:,1]]),np.min(delta[0,live]))
    return np.array(live),i,j,min_used
def availability(path):
    p,span,hz,n=training(path)
    r=p.X[0].shape[2]
    eligible,_,_,_,_=read(path,1)
    try:
        live,ix,jx,m=safe_indices(p.positions[0],span)
        stats=dict(usable=len(live),pairs=len(ix),triples=len(jx),min_ms=m*1000/hz)
    except ValueError:stats=dict(usable=0,pairs=0,triples=0,min_ms=np.nan)
    return dict(tag=path.name.split('-')[0],calibration=n,retained=len(p.rows),repeats=r,hz=hz,
         online=len(eligible),physical=sum(q[2]for q in eligible),**stats)
if __name__=='__main__':
    base=Path(sys.argv[1])
    a=[]
    for d in sorted((base/'s295features').glob('*-*')):
        if not (d/'summary.csv').exists():continue
        try:a.append(availability(d))
        except ValueError as e:print(d.name,str(e)[:90])
    if a:print(pd.DataFrame(a).to_string(index=False))
