"""S329. Matched order diagnostics against a held disjoint item template."""
from pathlib import Path
from math import comb
from functools import lru_cache
import numpy as np
import pandas as pd
from measure_source import BASE,ROOT
from stats_common import holm,describe
from sequential_minor import contrasts

def center(x):return x-x.mean(axis=-2,keepdims=True)
def advance(a,lag):
    if lag<1:raise ValueError(lag)
    x=np.zeros_like(a)
    x[:,lag:]=a[:,:-lag]
    return x
@lru_cache(None)
def L(n,h):
    u=contrasts(np.arange(n),h)
    return np.pad(u,((0,0),(0,h+1)))*(n-1)/(n-1-h)
def estimate(y,h):
    """Apply in true time coordinates. Template is ordered the same way."""
    n=y.shape[-2]
    return L(n,h)@y
def control(pre):
    k=np.arange(pre.shape[1])
    return dict(recent=np.concatenate((pre[:,:1],pre[:,:-1]),axis=1),
            constant=pre[:,:1],zero=0.,
            mean=np.concatenate((pre[:,:1],pre.cumsum(1)[:,:-1]/k[1:,None]),axis=1))
def cases(pre,post,previous,replay,h):
    d=control(pre)
    yield 'pre','ordinary',center(pre)
    for tag,c in d.items():yield 'pre',tag,estimate(pre-c,0)
    v=post-pre
    yield 'post','ordinary',center(v)
    yield 'post','unguarded',estimate(v,0)
    yield 'post','guarded',estimate(v,h)
    for label,y in [('past',previous),('injected',replay)]:
        yield label,'ordinary',center(y)
        yield label,'recent',estimate(y,0)

def assess(templates,pre,post,stim,gap,h,n,reverse=False):
    """Grouping is by non-target display order. No data-dependent exclusions."""
    if reverse:
        pre=pre[:,::-1];post=post[:,::-1];stim=stim[:,::-1]
    T=templates[stim]
    def reshape(x):return x.reshape(-1,n,x.shape[2])
    t=center(reshape(T))
    norm=np.sum(t*t)
    if not norm>0:raise ValueError('zero template')
    for role,method,v in cases(reshape(pre),reshape(post),reshape(advance(post-pre,gap)),
                reshape(advance(T,1)),h):
        assert v.shape==t.shape
        s=np.sum(v*t)/norm
        loss=np.sum((v-t)**2)/norm
        noise=np.sum(v*v)/norm
        np.testing.assert_allclose(loss,1-2*s+noise,rtol=1.e-10,atol=1.e-12)
        yield dict(size=n,reverse=reverse,response=role,method=method,alignment=s,
                   risk=loss,energy=noise,den=norm,groups=len(t))
def person(data,gap,h,groups=(10,20,200)):
    pre,post,stim=data
    assert pre.shape==post.shape and pre.shape[:2]==stim.shape
    r,m=stim.shape
    assert r%2==0 and (np.sort(stim,axis=1)==np.arange(m)).all()
    assert all(m%n==0 for n in groups)
    for stage,idx,sel in [('first',slice(0,r//2),slice(r//2,None)),('swapped',slice(r//2,None),slice(0,r//2))]:
        clean=post[idx]-pre[idx]
        v=np.take_along_axis(clean,stim[idx].argsort(1)[:,:,None],axis=1).mean(0)
        t=center(v)
        for n in groups:
            for rev in [False,True]:
                for u in assess(t,pre[sel],post[sel],stim[sel],gap,h,n,rev):
                    yield dict(stage=stage,**u)
def load(j,hz):
    p=BASE/f's322features/wave-on004018-{j//2+1:02}/sub-{j+1:02}-{hz}.npz'
    with np.load(p,allow_pickle=False)as x:
        v=x['physical'];i=x['index']
        assert x['gap']==1000//hz
        w=np.sort(i,axis=1)
        stim=v[w].astype(int)-1
        assert np.array_equal(stim,i.argsort(axis=1))
        ts=x['marker'][w]
        since=2 if hz==5 else 5
        assert np.min(ts[:,since:]-ts[:,:-since])>=240
        return x['pre'][w].astype(float),x['post'][w].astype(float),stim
def results(z,dst):
    ix=['hz','size','reverse','stage','response','method']
    h=z.groupby(ix).agg(n=('person','nunique'),mean=('alignment','mean'),median=('alignment','median'),
          sd=('alignment','std'),positive=('alignment',lambda a:(a>0).sum()),
          risk=('risk','mean'),energy=('energy','mean'),groups=('groups','sum')).reset_index()
    assert h.n.eq(16).all()
    h.to_csv(dst/'continuity.csv',index=False)
    q=z[(z['size']==10)&(~z.reverse)&(z.stage=='first')]
    test=[]
    for hz,g in q.groupby('hz'):
        v=g.pivot(index='person',columns=['response','method'],values='alignment')
        s={('pre','ordinary'):v['pre','ordinary'],('pre','change'):v['pre','recent']-v['pre','ordinary'],
           ('post','guarded'):v['post','guarded']}
        for (response,method),x in s.items():
            test.append(dict(hz=hz,response=response,method=method,**describe(x)))
    t=pd.DataFrame(test);t['holm_sign_p']=holm(t.sign_p)
    t.to_csv(dst/'tests.csv',index=False)
    print(h[(h['size']==10)&(~h.reverse)&(h.stage=='first')][['hz','response','method','mean','median','positive','risk']].round(5).to_string(index=False))
    print(t[['hz','response','method','negative','positive','holm_sign_p']].to_string(index=False))
def run():
    assert (ROOT.parent/'scratch/drive/jobs/Speed-Features-322.reassembled').exists()
    d=BASE/'s329out';d.mkdir(exist_ok=True)
    out=[]
    for hz in [5,20]:
        for j in range(16):
            rows=person(load(j,hz),2 if hz==5 else 5,1 if hz==5 else 4)
            out.extend(dict(hz=hz,person=j,**r)for r in rows)
    z=pd.DataFrame(out)
    z.to_csv(d/'continuity.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    results(z,ROOT/'results/S329')
if __name__=='__main__':run()

