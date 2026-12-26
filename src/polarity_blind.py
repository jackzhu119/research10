"""S300. Unlabelled polarity calibration within one person, no outcomes."""
from pathlib import Path
import sys
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from support_fit import GROUPS,load,prepare,line
from tu_panels import training,online,folders,COUNT
from tu_blind import available,combine,decision
from harmonic_views import moments,distinct,ensemble,compiled
from gain_orientation import cubic,residual,fifth
from harmonic_check import all_cubic
from harmonic_exact import iso
from sparse_sign import contrast

PRIMARY=('als','matrix','geo','guger','AMUSE','PASS','Center','RSVP')

def canonical(w):
    return w*np.sign(w[np.argmax(abs(w))])/np.linalg.norm(w)

def distinct_times(x,y):
    u=np.sort(y.ravel())
    a=x.ravel();idx=np.searchsorted(u,a)
    return np.minimum(abs(a-u[np.minimum(idx,len(u)-1)]),abs(a-u[np.maximum(0,idx-1)])).min()

def subsets(axes,run,width):
    """Cross-axis and cross-trial checks within every acquisition run."""
    t=np.concatenate(axes,axis=1)
    r=t.shape[-1]
    groups=[t[np.asarray(run)==j] for j in np.unique(run)]
    delta=np.zeros((r,r))
    for i,j in combinations(range(r),2):
        delta[i,j]=min(distinct_times(u[...,i],u[...,j]) for u in groups)
    def find(d):
        # Lexicographically first complete subset, not adaptively chosen.
        for v in combinations(range(r),d):
            if min(np.diff(v))<2:continue
            dist=min(delta[i,j]for i,j in combinations(v,2))
            if dist>=width:return np.array(v),float(dist)
        return np.array([],int),np.nan
    return {**{str(j):find(j)for j in (3,5)},'all':(np.arange(r),np.nan)}

def marginal(y):
    # axes x views x trials x items. One scalar noise variance and gain.
    a,r,t,k=y.shape
    v=np.sum((y-y.mean(1,keepdims=True))**2)/(a*(r-1)*(t-1)*(k-1))
    if v<=0:raise ValueError('zero repeat variance')
    z=y.mean(1).reshape(-1,k)*np.sqrt(r/v)
    # Profile each sign. Beyond this radius the derivative is nonpositive.
    m=1-1/k
    upper=np.max(abs(z))/m
    if upper==0:return 0.
    def best(obs):
        grid=np.linspace(0.,upper,65)
        def value(x):
            u=np.asarray(x)
            return logsumexp(u[...,None,None]*obs,axis=-1).mean(-1)-np.log(k)-.5*m*u*u
        b=value(grid)
        best=max(b)
        for j in range(len(b)-1):
            if b[j]>=b[j-1]and b[j]>=b[j+1]or j==0:
                w=minimize_scalar(lambda x:-value(x),method='bounded',
                    bounds=(grid[max(j-1,0)],grid[j+1]),options={'xatol':1.e-12})
                best=max(best,-float(w.fun))
        return best
    return best(z)-best(-z)

@lru_cache(None)
def plan(r,d):
    rules=[moments(r,d)]
    if d==5 and r==5:rules.append(distinct(r,d))
    return compiled(r,d,rules)

def fit_sign(x,limited=True):
    """Axes x r x trials x physical. No item metadata or answers."""
    y=residual(x)
    if not np.isfinite(y).all():raise ValueError('incomplete')
    r=y.shape[1]
    m=y.mean(1)
    a=dict(raw3=cubic(m).mean(),raw5=fifth(m).mean(),iso5=iso(y).mean(),
           sparse=contrast(m).mean(),likelihood=marginal(y))
    if limited:
        a['cross3']=all_cubic(y).mean()
        a['harm3']=ensemble(y,cubic,plan(r,3))[:,0].mean()
        q=ensemble(y,fifth,plan(r,5)).mean(0)
        a['harm5']=q[0]
        if r==5:a['cross5']=q[1]
    return a

def data_bnci(base,tag):
    p=load(base,tag);b=load(base,tag,'pre')
    pool={s:prepare(item)for s,item in p.items()}
    for i,item in p.items():
        w=canonical(line([u for j,u in pool.items()if j!=i])[0])
        L=len(item.rows)//2
        r=np.array([key[2]for key in item.rows])
        pos=np.concatenate(item.positions,axis=1)
        for j in np.intersect1d(r[:L],r[L:]):
            if distinct_times(pos[:L][r[:L]==j],pos[L:][r[L:]==j])<1600:
                raise ValueError('chronological raw overlap')
        sample=subsets(tuple(t[:L]for t in item.positions),r[:L],850.)
        y=np.stack([(x[:L]@w).transpose(2,0,1)for x in item.X])
        a=[x[L:].mean(2)for x in item.X]
        c=[x[L:].mean(2)for x in b[i].X]
        assert item.rows==b[i].rows
        yield i,w,y,sample,1.,np.arange(L,len(item.rows)),a,c

def data_tu(base,tag):
    src=folders(base,tag)
    ds,_=available(src,8)
    if len(ds)<3:raise ValueError('too few donors')
    for i,path in enumerate(src):
        bank=[v for j,v in ds.items() if i!=j]
        w=canonical(combine(np.mean([v.power for v in bank],axis=0),sum(v.pooled for v in bank),
                            sum(v.samples for v in bank))[0])
        try:p,width,hz,_=training(path)
        except ValueError as e:
            if not str(e).startswith('no physical calibration panel'):raise
            yield i,w,None,{},None,None,None,None
            continue
        sample=subsets(p.positions,np.zeros(len(p.rows),int),width)
        y=np.stack([(x@w).transpose(2,0,1)for x in p.X])
        try:key,a,c=online(path)
        except ValueError as e:
            if 'no physical online episodes'not in str(e):raise
            yield i,w,None,{},None,None,None,None
            continue
        yield i,w,y,sample,1000./hz,key,[a],[c]

def run(base,tag):
    path=base/f's300fits-{tag}';path.mkdir(exist_ok=True)
    stream=data_bnci(base,tag)if tag in GROUPS else data_tu(base,tag)
    notes=[];entries=[]
    for i,w,y,sample,scale,keys,te,pre in stream:
        if y is None:
            notes.extend(dict(person=i,budget=b,available=False)for b in ('3','5','all'))
            continue
        waves={}
        for view,X in [('post',te),('pre',pre)]:
            for code,v in [('plus',w),('minus',-w)]:
                waves[view+'_'+code]=np.stack([decision(x,v)[0]for x in X])
            waves[view+'_scores']=np.stack([x@w for x in X])
        np.savez_compressed(path/f'forecast-{i}.npz',w=w,keys=keys,**waves)
        for b,(idx,dist)in sample.items():
            n0=y.shape[-2]
            notes.append(dict(person=i,budget=b,available=len(idx)>0,gap_ms=dist*scale,
                              selected=' '.join(map(str,idx)),views=len(idx),calibration=n0,observed=len(keys)))
            if len(idx)==0:continue
            score=fit_sign(y[:,idx],b!='all')
            flip=fit_sign(-y[:,idx],b!='all')
            for model,s in score.items():
                assert np.isfinite(s)
                if s!=-flip[model]and abs(s+flip[model])>1.e-9*(1+abs(s)):
                    raise ValueError((model,s,flip[model]))
                entries.append(dict(person=i,budget=b,method=model,value=s,sign=int(np.sign(s))))
    t=pd.DataFrame(notes)
    t.to_csv(path/'available.csv',index=False)
    pd.DataFrame(entries).to_csv(path/'sign.csv',index=False)
    print(tag,t.groupby('budget').agg(known=('available','size'),use=('available','sum'),min_ms=('gap_ms','min')).round(1).to_dict())
if __name__=='__main__':
    for k in sys.argv[2:]:run(Path(sys.argv[1]),k)
