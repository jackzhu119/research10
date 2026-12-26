"""Controlled S287a examples: unknown command frequencies and noise structure.

Compares population moment expectation to its finite-sample behavior. No
simulation calibrated to the empirical signal. The adverse perturbation
is deliberately constructed to violate the lag assumption.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from hidden_moment import pairs,center
ROOT=Path(__file__).resolve().parents[1]

def simulate(base):
    rng=np.random.default_rng(28727)
    with np.load(base/'s287kernels/P00.npz',allow_pickle=False)as f:
        B,g=f['columns'],f['group'];n=len(g)
        kern={k:f[k]for k in ['plain','diagonal','pooled','full']}
    M=center(g);v=pairs(B)@M;v/=np.linalg.norm(v,axis=1,keepdims=True)
    per={k:(v@A*v).sum(1)for k,A in kern.items()}
    weak=int(np.argmin(per['pooled']))
    # h=e_0. Nonzero induced signal energy per row: 1/9 of one noise component.
    alpha=np.sqrt(n)/3
    h=np.eye(4)[0];r=np.eye(4)[1]
    S=np.diag([1.,2.,.3,.4]);T=np.diag([1.,.4,1.5,.6])
    R=toeplitz(.75**np.arange(n));L=np.linalg.cholesky(R)
    D=np.diag(np.linspace(.3,2.,n))
    def top(K):
        return (np.linalg.eigh(K)[1][0,-1]**2)
    ans=[]
    for scenario in ('heterogeneous','colored','concentrated','nonstationary'):
        colored=scenario!='heterogeneous'
        adverse=scenario=='nonstationary'
        exclusive=scenario in ('concentrated','nonstationary')
        # A random signed nuisance in the signal's temporal pattern and
        # another feature is not exchangeable with stationary noise.
        a=v[weak]
        observed={k:[]for k in kern}
        for rep in range(48):
            N=494
            idx=np.full(N,weak)if exclusive else rng.integers(len(v),size=N)
            x=alpha*v[idx,:,None]*rng.choice([-1.,1.],size=(N,1,1))*h
            x+=rng.standard_normal(x.shape)*np.sqrt(np.diag(D))[:,None]*np.sqrt(np.diag(T))
            if colored:x+=(L@rng.standard_normal(x.shape))*np.sqrt(np.diag(S))
            if adverse:x+=2*alpha*a[:,None]*rng.choice([-1.,1.],size=(N,1,1))*r
            for k,A in kern.items():
                z=np.mean(x.transpose(0,2,1)@A@x,axis=0)
                observed[k].append(z)
        for k,A in kern.items():
            signal=alpha**2*(per[k][weak]if exclusive else per[k].mean())
            truth=signal*np.outer(h,h)
            noise=(A*D).sum()*T
            if colored:noise+=(A*R).sum()*S
            if adverse:noise+=4*alpha**2*(a@A@a)*np.outer(r,r)
            theory=truth+noise
            if k in ('full','pooled') and not adverse:np.testing.assert_allclose(noise,0,atol=1.e-10)
            if k=='full'and adverse:assert top(theory)<1.e-8
            vals=np.stack(observed[k])
            dist=np.array([top(u)for u in vals])
            se=np.std(vals,axis=0,ddof=1)/np.sqrt(len(vals))
            ratio=np.max(np.abs((vals.mean(0)-theory)/se))
            ans.append(dict(scenario=scenario,kernel=k,rows=n,sets=N,repeats=len(vals),energy=signal,
                bias_norm=np.linalg.norm(noise),population_alignment=top(theory),alignment=dist.mean(),
                median_alignment=np.median(dist),mcse=dist.std(ddof=1)/np.sqrt(len(vals)),
                max_abs_mean_z=ratio))
    return pd.DataFrame(ans)
if __name__=='__main__':
    d=simulate(Path(sys.argv[1]))
    d.to_csv(ROOT/'results/S287/stress.csv',index=False)
    print(d[['scenario','kernel','energy','bias_norm','population_alignment','alignment','mcse','max_abs_mean_z']].round(5).to_string(index=False))
