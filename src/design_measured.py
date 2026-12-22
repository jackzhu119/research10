"""S196. Compare prediction with assignment evidence using frozen external EEG models."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from design_evidence import controls,sweep,local,lower,uniform
from multisite_source import sha
from local_balance import segments
from order_evidence import Margin
from stats_common import describe,holm

STUDIES=['Dreyer','Cho','Farabbi']
def released(folder):
    rows=pd.read_csv(folder/'receipts.csv')
    with np.load(folder/'model.npz') as models:
        for r in rows[rows.dataset.isin(STUDIES)].itertuples():
            src=folder/r.file
            if sha(src)!=r.sha256 or src.stat().st_size!=r.bytes:raise ValueError('Data identity')
            model=Margin(*models['omit_'+r.dataset])
            with np.load(src) as f:
                v={k:f[k] for k in ['y','score','run','visit','phase']}
                np.testing.assert_allclose(v['score'],model.predict(f['x']),atol=1.e-12)
            for ix in segments(v,'run'):
                y=v['y'][ix]
                if len(ix)!=40:
                    assert r.dataset=='Dreyer' and len(ix)==32
                    continue
                assert y.sum()==20
                tag=dict(study=r.dataset,person=r.person,visit=v['visit'][ix[0]],run=v['run'][ix[0]],role=v['phase'][ix[0]])
                yield tag,y.astype(int),v['score'][ix]

def strategies(r,m):
    p=.5+.5*(1-1/m)**m
    clock=np.tile([1.,-1.],m)*np.log(p/(1-p))
    return dict(current=r,clock=clock,combined=r+clock,lag=-np.r_[0.,r[:-1]])

def audit_run(y,s,prior):
    m=len(y)//2
    h,d,a,r,lo,hi=local(y,s,m)
    k=int(y[::2].sum())
    z=sweep(y,s,m,prior)
    fixed=z['grid'][:,k]
    np.testing.assert_allclose(fixed[-1],z['robust'][-1],atol=1.e-10)
    v=(k-a)/r
    # True terminal k is restricted to retrospective decomposition only.
    available=(v>0)&(v<1.)
    return dict(accuracy=.5+.5*np.sign((2*y-1)*s),
              nominal=np.diff(z['nominal'],prepend=0),robust=z['robust'],
              fixed=np.diff(fixed,prepend=0),available=available.astype(float),
              quota=np.diff(uniform(y,s,m),prepend=0),
              ordinary=np.log(2)-np.logaddexp(0.,-(2*y-1)*s))

def mean_log(values):
    return logsumexp(values)-np.log(len(values))

def summary(x,dest,reps=None):
    keys=['study','method']
    fields=['accuracy','ordinary','nominal','fixed','quota','available']
    v=x.groupby(keys+['person'])[fields].mean()
    t=v.groupby(keys).mean().join(x.groupby(keys).agg(people=('person','nunique'),events=('accuracy','size')))
    t['fixed_per_choice']=v.fixed.div(v.available).groupby(keys).mean()
    t['log_arithmetic_e']=x.groupby(keys+['person','visit','run']).fixed.sum().groupby(
        keys+['person']).apply(mean_log).groupby(keys).apply(mean_log)
    t.to_csv(dest/'summary.csv')
    x.groupby(keys+['role','person'])[fields].mean().groupby(keys+['role']).mean().to_csv(dest/'roles.csv')
    x.groupby(keys+['position','person'])[['robust']+fields].mean().groupby(keys+['position']).mean().to_csv(dest/'timing.csv')
    terms=[]
    for (ds,method),group in v.groupby(keys):
        if method in ['current','lag','clock']:
            terms.append(dict(study=ds,method=method,**describe(group.fixed)))
    e=pd.DataFrame(terms)
    for c in ['p','sign_p']:e['holm_'+c]=holm(e[c])
    e.to_csv(dest/'effects.csv',index=False)
    print(t[['accuracy','ordinary','nominal','fixed','quota','available','people','events','log_arithmetic_e']].round(5).to_string())
    print(e[['study','method','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(7).to_string(index=False))

def run(folder,log,dest):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    rows=[];prior=controls(20)['swap'];witness=set()
    for tag,y,z in released(folder):
        forecasts=strategies(z,20)
        forecasts['lag_truth']=-np.log(3)*np.r_[0,2*y[:-1]-1]
        for name,s in forecasts.items():
            v=audit_run(y,s,prior)
            if tag['study'] not in witness:
                np.testing.assert_allclose(v['robust'],lower(y,s,20)[0],atol=1.e-10)
            rows.append(pd.DataFrame(dict(**tag,method=name,position=np.arange(1,41),**v)))
        witness.add(tag['study'])
    t=pd.concat(rows,ignore_index=True)
    assert len(t)==(518+263+144)*40*5
    t.to_csv(log/'measured.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
