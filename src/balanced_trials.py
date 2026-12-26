"""S339. Estimate the contribution of changing composition in a trial group.

Let n positions contain m marked trials under uniform random ordering.
Write q=m/n, p_t for fraction marked among r positions remaining before
a draw. For arbitrary predictable A_t, (x_t-p_t) A_t is a martingale
difference and has conditional second moment p_t(1-p_t) A_t^2.
The ordinary marked-minus-other contrast on A is the sum of these
terms and (p_t-q)A_t, divided by n q(1-q). If A is the previous mark,
the expectation is -1/n when the first entry is a pre-block quantity:
each within-block pair contributes -q(1-q)/(n-1). For a time-homogeneous
additive direct effect delta on the previous trial, its own immediate
contribution is -delta/n. More general past responses can differ.

For current responses Y the scaled centered score uses
E[p_t(1-p_t)] = q(1-q) n(r-1)/(r(n-1)) by hypergeometric sampling.
It averages state-dependent direct effects with overlap weights,
when the binary history suffices for conditional randomization. Under
an additive constant direct effect this recovers that effect. Distinct
token labels can be assigned independently at random to marked and
unmarked positions. Multiplying any S335 estimate on those token means
by the group contrast gives w'G Y, w=(x-q)/(nq(1-q)). No actual hidden
token order is needed. The first position of the full condition has no
observed predecessor and contributes zero to each past score.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from guard_linear import guard,project
from stats_common import describe,holm
from measure_source import ROOT,BASE

def probabilities(x):
    n=x.shape[-1]
    assert np.isin(x,[0,1]).all()
    m=x.sum(-1);assert np.ptp(m)==0 and 0<m.min()<n
    r=np.arange(n,0,-1)
    p=x[...,::-1].cumsum(-1)[...,::-1]/r
    q=float(m.flat[0]/n)
    np.testing.assert_allclose(p[...,0],q)
    np.testing.assert_allclose(p[...,-1],x[...,-1])
    history=np.cumsum(x-q,axis=-1)-(x-q)
    np.testing.assert_allclose(p-q,-history/r,atol=1.e-12)
    return q,p,np.sum((r-1)/r)/(n-1)
def previous(x):
    """Run boundary only, never cross between subjects or conditions."""
    y=x.reshape(*x.shape[:-2],-1)
    return np.concatenate((np.zeros_like(y[...,:1]),y[...,:-1]),axis=-1).reshape(x.shape)

def rules(T):
    n=T.shape[-1]
    v=T.reshape(-1,n);M=v.T@v/len(v)
    # The final assignment is known from the prefix. The full centered
    # binary design is singular, and every admissible G has last column
    # zero. Complete the unused direction independently, preserving the
    # objective EXACTLY for all feasible rules, without regularization.
    assert np.linalg.matrix_rank(v[:,:-1])==n-1
    M[-1,:]=M[:,-1]=0.
    M[-1,-1]=np.trace(M)/(n-1)
    K=guard(n,0);D=np.ones((n,1))
    a=project(K,np.eye(n)).G
    b=project(K,M).G
    c=project(K,M,D).G
    d=project(K,np.eye(n),D).G
    # Past-mean correction, uniform weights after omitting the first.
    from sequential_minor import contrasts
    I=np.eye(n);u=contrasts(np.arange(n),start=1)
    prior=(I[1:-1]-I.cumsum(0)[:-2]/np.arange(1,n-1)[:,None])
    return dict(calibrated=a,learned=b,learned_invariant=c,iid_invariant=d,
                past_mean=(n-1)/(n-2)*u@prior)
def outputs(x,y,fit):
    n=x.shape[-1]
    q,p,rho=probabilities(x)
    norm=n*q*(1-q)
    direct=(x-q)/norm;innovation=(x-p)/norm
    A=np.sum(direct*y,-1)
    H=np.sum((p-q)*y,-1)/norm
    N=np.sum(innovation*y,-1)
    np.testing.assert_allclose(A,H+N,atol=1.e-12)
    v=dict(ordinary=A,composition=H,innovation=N)
    for key,g in fit.items():
        v[key]=np.sum((direct@g)*y,-1)
    np.testing.assert_allclose(v['calibrated'],N/rho,atol=1.e-11)
    return v
def read(study):
    f=BASE/f's339arrays/study{study}.npz'
    with np.load(f,allow_pickle=False)as d:
        x={k:d[k].astype(float)for k in d.files}
    return x
def collect():
    t=read(1);fits={}
    for field,u in t.items():
        mu=u.mean()
        for part in ['previous','current']:
            a=previous(u-mu)if part=='previous'else u-mu
            fits[field,part]=mu,rules(a)
    rows=[];bins=[];packed={}
    for study in range(1,5):
        d=read(study);x=d['x'];n=x.shape[-1];q,p,r=probabilities(x)
        for label,y in d.items():
            for part in ['previous','current']:
                mu,fit=fits[label,part]
                a=previous(y-mu)if part=='previous'else y-mu
                raw=previous(y)if part=='previous'else y
                v=outputs(x,a,fit)
                s=outputs(x,raw,fit)
                for key in ['ordinary','innovation','composition']:
                    v['uncentered_'+key]=s[key]
                for k,z in v.items():
                    val=z.mean(axis=(1,2))
                    blocks=np.mean(z**2,axis=(1,2))
                    for j,(value,risk)in enumerate(zip(val,blocks)):
                        rows.append(dict(study=study,person=j,part=part,outcome=label,method=k,
                                    estimate=value,block_second=risk))
                    packed[f'{study}_{label}_{part}_{k}']=z
                for i in range(n):
                    h=a[...,i];delta=x[...,i]-q;forecast=p[...,i]-q
                    bins.append(dict(study=study,part=part,outcome=label,
                     position=i+1,A=np.mean(h*delta)/(n*q*(1-q)),
                     H=np.mean(h*forecast)/(n*q*(1-q)),N=np.mean(h*(delta-forecast))/(n*q*(1-q)),
                     random_variation=np.mean(p[...,i]*(1-p[...,i]))))
    return pd.DataFrame(rows),pd.DataFrame(bins),packed

def tables(a):
    v=a.copy();v['sq']=v.estimate**2
    agg=v.groupby(['study','part','outcome','method']).agg(n=('person','size'),
       mean=('estimate','mean'),sd=('estimate','std'),median=('estimate','median'),
       positive=('estimate',lambda x:(x>0).sum()),person_second=('sq','mean'),
       block_second=('block_second','mean')).reset_index()
    g=a[(a.outcome=='correct')&(a.study!=1)]
    test=[]
    for s,q in g.groupby('study'):
        w=q.pivot(index='person',columns=['part','method'],values='estimate')
        for k in ['ordinary','composition','innovation','calibrated']:
            part='current'if k=='calibrated'else'previous'
            test.append(dict(study=s,part=part,method=k,**describe(w[part,k])))
    t=pd.DataFrame(test)
    for col in ['p','sign_p']:t['holm_'+col]=holm(t[col])
    return agg,t

def run():
    assert (ROOT.parent/'scratch/drive/jobs/Responses-339.reassembled').exists()
    a,b,packed=collect()
    dst=BASE/'s339out';dst.mkdir(exist_ok=True)
    out=ROOT/'results/S339';out.mkdir(exist_ok=True)
    a.to_csv(dst/'participants.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    np.savez_compressed(dst/'groups.npz',**packed)
    h,t=tables(a)
    h.to_csv(out/'effects.csv',index=False);b.to_csv(out/'position.csv',index=False)
    t.to_csv(out/'tests.csv',index=False)
    print(t[['study','part','method','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    g=h[h.method.isin(['ordinary','composition','innovation','calibrated','learned','learned_invariant','past_mean'])]
    j=g[(g.outcome.isin(['correct','x']))&(g.part=='previous')]
    print(j.pivot(index=['outcome','study'],columns='method',values='mean').round(6).to_string())
    print(j[j.outcome=='correct'].pivot(index='study',columns='method',values='person_second').round(7).to_string())
if __name__=='__main__':run()
