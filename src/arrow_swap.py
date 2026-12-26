"""S344. External task transfer with all target directions standardized.

The four symbols encode 2*conflict + target. Conditions use the target
hand dictated by the stimulus, independent of the observed response.
The 16-word menu reserves two of each symbol, for every pair of symbols.
Two-arm and target-specific estimates can have different background laws.
"""
from itertools import product
import numpy as np
import pandas as pd
from stats_common import describe,holm
from shared_exposure import Menu,full
from slice_effect import score
from measure_source import ROOT,BASE

def feature(s,t):
    return np.concatenate((np.ones((*s.shape,1)),np.eye(4)[s][...,1:],
                          np.eye(4)[t][...,1:]),axis=-1)
def loo(X,Y,person):
    """Pooled additive fit, subtract each person's entire contribution."""
    a=np.einsum('bri,brj->bij',X,X);b=np.einsum('bri,brj->bij',X,Y)
    A=a.sum(0);B=b.sum(0)
    out=np.zeros_like(Y)
    for p in np.unique(person):
        keep=person==p
        q=np.linalg.solve(A-a[keep].sum(0),B-b[keep].sum(0))
        out[keep]=X[keep]@q
    return out
def labels(x,lag,t):
    s=x[:,t-lag];u=x[:,t]
    beta=(2*(s//2)-1)*(2*(u//2)-1)
    same=(s%2==u%2)
    return s,u,beta,same
def operators(x,lag,t):
    s,u,beta,same=labels(x,lag,t)
    allpairs=full((10,)*4,2)
    z=np.stack([(x==i)[:,::-1].cumsum(1)[:,::-1][:,t+1]for i in range(4)],axis=-1)
    w=np.stack([s,u],axis=-1)
    raw=allpairs.weights(w,z)*beta/4
    smaller=np.zeros_like(raw)
    for a,b in product(range(2),repeat=2):
        local=Menu.create((10,)*4,product([a,a+2],[b,b+2]))
        smaller+=local.weights(w,z)*beta/4
    fixed=np.stack([score(x//2,[j-lag,j],j+1)for j in t],axis=1)
    marginal=beta/4*40*39/(10*(10-(s==u).astype(int)))
    maps=dict(shared=raw,same=2*raw*same,opposite=2*raw*(~same),
              separate=smaller,binary=fixed,unconditional=marginal)
    np.testing.assert_allclose(maps['shared'],.5*(maps['same']+maps['opposite']))
    return maps
def one(x,person,Y,lag,part):
    t=np.arange(2 if part=='current'else 3,34)
    s,u,_,same=labels(x,lag,t)
    cov=feature(s,u)
    observed=Y[:,t if part=='current'else t-3]
    adjusted=observed-loo(cov,observed,person)
    weights=operators(x,lag,t)
    rows=[]
    for method,w in weights.items():
        for label,y in [('adjusted',adjusted),('raw',observed)]:
            scores=w[...,None]*y
            for pid in np.unique(person):
                j=person==pid
                v=scores[j].mean((0,1));sq=(scores[j]**2).mean((0,1))
                for k,name in enumerate(['correct','available','time']):
                    rows.append(dict(person=pid,lag=lag,part=part,model=method,rule=label,
                          outcome=name,effect=v[k],second=sq[k],mean_weight=np.mean(np.abs(w[j]))/4,
                          effective_fraction=np.mean(w[j]!=0)))
    # Standard empirical per-person four-cell difference.
    for pid in np.unique(person):
        j=person==pid
        means=[observed[(s//2==a)&(u//2==b)&j[:,None]].mean(0)for a,b in product(range(2),repeat=2)]
        v=means[3]-means[2]-means[1]+means[0]
        assert np.isfinite(v).all()
        for k,name in enumerate(['correct','available','time']):
            rows.append(dict(person=pid,lag=lag,part=part,model='observed_cells',
                   rule='raw',outcome=name,effect=v[k]))
    return pd.DataFrame(rows)
def contrasts(a):
    w=a[(a.outcome=='correct')&(a.rule=='adjusted')].pivot(index='person',
                  columns=['part','lag','model'],values='effect')
    v=w['current']
    comp=dict(lag1=v[1,'shared'],lag2=v[2,'shared'],lag2_minus_1=v[2,'shared']-v[1,'shared'],
           target1=v[1,'same']-v[1,'opposite'],target2=v[2,'same']-v[2,'opposite'],prior=w['prior',2,'shared'])
    t=pd.DataFrame([dict(comparison=k,**describe(x))for k,x in comp.items()])
    for key in ['p','sign_p']:t['holm_'+key]=holm(t[key])
    return t

def run():
    assert (ROOT.parent/'scratch/drive/jobs/Arrow-Training-344.reassembled').exists()
    dst=BASE/'s344out';dst.mkdir(exist_ok=True)
    out=ROOT/'results/S344'
    with np.load(BASE/'s344arrays/native.npz',allow_pickle=False)as d:
        x=d['stim'];pid=d['person']
        Y=np.stack([d[key]for key in ['correct','available','time']],axis=2)
    allrows=[];tests=[]
    for stage,ix in [('all',np.ones(len(pid),bool)),('complete',np.bincount(pid)[pid]==10)]:
        a=pd.concat([one(x[ix],pid[ix],Y[ix],l,k)for l,k in [(1,'current'),(2,'current'),(2,'prior')]])
        t=contrasts(a)
        allrows.append(a.assign(subset=stage));tests.append(t.assign(subset=stage))
    scores=pd.concat(allrows,ignore_index=True);t=pd.concat(tests,ignore_index=True)
    scores.to_csv(dst/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    assert set(t.n)=={40,37}
    t.to_csv(out/'tests.csv',index=False)
    v=scores.groupby(['subset','part','lag','outcome','model','rule']).agg(n=('effect','size'),
         estimate=('effect','mean'),median=('effect','median'),sd=('effect','std'),second=('second','mean'),
         mass=('mean_weight','mean'),used=('effective_fraction','mean'))
    v.to_csv(out/'scores.csv')
    print(t[['subset','comparison','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(v.xs(('all','current','correct','adjusted'),level=('subset','part','outcome','rule')).round(5))
if __name__=='__main__':run()
