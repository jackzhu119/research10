"""Enumerate every label path and finite observation. No Monte Carlo approximation."""
from itertools import product,combinations
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.special import logsumexp
from design_evidence import lower,sweep,uniform,controls

def paths(m):
    y=np.zeros((len(list(combinations(range(2*m),m))),2*m),int)
    for j,c in enumerate(combinations(range(2*m),m)):y[j,list(c)]=1
    return y

def choices(y,case,tilt):
    m=len(y)//2
    if case=='parity':yield tilt*np.tile([1.,-1.],m),1.
    elif case=='last_only':
        x=np.zeros(len(y));x[-1]=np.log(9)*(2*(m-y[:-1].sum())-1)
        yield x,1.
    elif case=='carry':yield -np.log(3)*np.r_[0,2*y[:-1]-1],1.
    else:
        prob=.5 if case=='noise' else .75
        for bits in product([0,1],repeat=2*m):
            z=np.array(bits);p=np.prod(np.where(z==y,prob,1-prob))
            yield np.log(3)*(2*z-1)*(-1 if case=='wrong' else 1),p

def law(m):
    bank=paths(m);k=bank[:,::2].sum(1)
    pk=controls(m)['swap']
    mass=pk[k]/np.bincount(k)[k]
    np.testing.assert_allclose(mass.sum(),1)
    return bank,k,mass,pk

def crossing(x,p):
    peak=np.maximum(1.,x)
    j=np.argsort(-peak)
    return (peak[j]*p[j].cumsum()).max()

def experiment(m,case):
    bank,k,mass,pk=law(m);q=sum(pk*np.arange(m+1))/m
    tilt=np.log(q/(1-q));rows=[]
    for j,y in enumerate(bank):
        for x,weight in choices(y,case,tilt):
            z=sweep(y,x,m,pk);r,arg=lower(y,x,m)
            np.testing.assert_allclose(r,z['robust'],atol=1.e-11)
            np.testing.assert_allclose(z['probability'],mass[j],atol=1.e-12)
            # Full path likelihood normalized as if the scores had no dependence on past labels.
            batch=x@y-logsumexp(bank@x,b=mass)
            rows.append(dict(k=k[j],mass=weight*mass[j],nominal=z['nominal'][-1],
                robust=r[-1],quota=uniform(y,x,m)[-1],batch=batch,peak=np.exp(max(r)),
                given_max=np.exp(max(z['grid'][:,k[j]])),
                loss=(z['grid'][:,k[j]]-r).mean()))
    d=pd.DataFrame(rows)
    np.testing.assert_allclose(d.mass.sum(),1)
    valid=case not in ['signal','wrong']
    summary=dict(m=m,case=case,rows=len(d),null=valid)
    for c in ['robust','nominal','quota','batch']:
        summary[c+'_log']=d.mass@d[c]
        summary[c+'_mean']=d.mass@np.exp(d[c])
    summary['cost_middle']=d.mass@d.loss
    if valid:np.testing.assert_allclose([summary['nominal_mean'],summary['robust_mean']],1,atol=1.e-12)
    by=[]
    for key,b in d.groupby('k'):
        p=b.mass.to_numpy()/pk[key]
        e=p@np.exp(b.robust);u=crossing(b.peak.to_numpy(),p);v=crossing(b.given_max.to_numpy(),p)
        if valid:
            np.testing.assert_allclose(e,1,atol=1.e-12)
            if max(u,v)>1+1.e-10:raise ArithmeticError('Crossing')
        by.append(dict(case=case,k=key,m=m,null=valid,mass=pk[key],endpoint=e,
                robust_crossing=u,known_crossing=v))
    return summary,by

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    d=[];o=[]
    for m in [2,3,4,5]:
        cases=['parity','last_only','carry']
        if m<=3:cases+=['noise','signal','wrong']
        for case in cases:
            u,v=experiment(m,case)
            d.append(u);o.extend(v)
    s=pd.DataFrame(d);s.to_csv(dest/'finite.csv',index=False)
    pd.DataFrame(o).to_csv(dest/'conditional.csv',index=False)
    print(s[s.m==3].round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
