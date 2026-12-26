"""S298/299. Matched five-observation simulation. No threshold fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import get_context
from gain_checks import cases
from gain_orientation import cubic,fifth,residual
from harmonic_views import compiled,ensemble,distinct,subsample,moments,simple
from harmonic_exact import iso,out
from sparse_sign import contrast,margin

NOISE=('gaussian_low','gaussian_unit','skew','cell_shared','correlated_t14')
METHODS=('raw3','cross3','harm3','raw5','cross5','harm5','iso5','sparse','triples5','triples_harm5','quads_harm5')
def setup():
    b=compiled(5,3,[moments(5,3)])
    main=compiled(5,5,[distinct(5,5),moments(5,5),subsample(5,3,simple(3,5)),
                      subsample(5,3,moments(3,5)),subsample(5,4,moments(4,5))])
    return b,main
def all_cubic(x):
    r=x.shape[-3]
    a=x.sum(-3);b=(x*x).sum(-3);c=(x*x*x).sum(-3)
    return (a**3-3*a*b+2*c).sum((-2,-1))/(r*(r-1)*(r-2)*x.shape[-2])
def methods(y,plans):
    b,main=plans
    z=y.mean(-3)
    h=ensemble(y,cubic,b)[...,0]
    f=ensemble(y,fifth,main)
    return np.stack([cubic(z),all_cubic(y),h,fifth(z),f[...,0],f[...,1],iso(y),contrast(z),
                     f[...,2],f[...,3],f[...,4]],-1)
def noise_gen(rng,noise,b,k,labels,R=5):
    t=len(labels);shape=(b,R,t,k)
    if noise=='gaussian_low':return rng.normal(size=shape)*.25
    if noise=='gaussian_unit':return rng.normal(size=shape)
    if noise=='skew':
        scale=.65*(1+.5*np.eye(k)[labels])
        return (1-rng.exponential(size=shape))*scale
    if noise=='cell_shared':return .4*rng.normal(size=shape)+.65*(1-rng.exponential(size=(b,1,t,k)))
    if noise=='correlated_t14':
        # Dense rank-one correlated component plus heterogeneous marginal scales.
        s=rng.normal(size=(b,R,1,1))
        a=np.sin(np.arange(t*k).reshape(t,k))
        z=.7*rng.normal(size=shape)+s*a
        return z*(1+.5*a)*np.sqrt(12/rng.chisquare(14,size=(b,R,1,1)))
    raise ValueError(noise)
def evaluate(job):
    ix,name,noise,panels,block=job
    k=4;R=5
    labels,g=cases()[name]
    signal=np.asarray(g)[:,None]*np.eye(k)[labels]
    t=len(signal);z=residual(signal)
    rng=np.random.default_rng([299361,ix])
    plans=setup()
    assert panels%block==0
    groups=[]
    for _ in range(panels//block):
        shift=3*(rng.normal(size=(block,R,1,k))+rng.normal(size=(block,R,t,1)))
        noise0=noise_gen(rng,noise,block,k,labels)
        groups.append(methods(residual(signal+shift+noise0),plans))
    a=np.vstack(groups)
    assert np.isfinite(a).all()
    rows=[]
    alias=bool(margin(signal)==0)
    for j,m in enumerate(METHODS):
        vals=a[:,j];sd=vals.std(ddof=1);se=sd/np.sqrt(panels)
        target=float(margin(signal)/2 if m=='sparse'else cubic(z)if m.endswith('3')else fifth(z))
        if abs(target)<1.e-12:target=0.
        u=a[:,1 if m.endswith('3')else 4]
        ref=a[:,1]
        hit=(vals>0).astype(float)+.5*(vals==0)
        diff=hit-((u>0)+.5*(u==0));other=hit-((ref>0)+.5*(ref==0))
        rows.append(dict(case=name if name!='null'else 'no_signal',noise=noise,method=m,panels=panels,alias=alias,target=target,
            mean=vals.mean(),sd=sd,se=se,z_error=(vals.mean()-target)/se,rmse=np.sqrt(np.mean((vals-target)**2)),
            positive=hit.mean(),vs_cross=diff.mean(),diff_se=diff.std(ddof=1)/np.sqrt(panels),
            vs_cubic=other.mean(),vs_cubic_se=other.std(ddof=1)/np.sqrt(panels),
            vs_cross_variance=sd**2/u.var(ddof=1)if m!='sparse'else np.nan))
    return rows

def run(panels=20000,block=400,workers=2):
    jobs=[(i,name,noise,panels,block)for i,(name,noise)in enumerate((x,y) for x in cases()for y in NOISE)]
    with get_context('spawn').Pool(workers)as pool:
        rows=[v for r in pool.imap(evaluate,jobs)for v in r]
    t=pd.DataFrame(rows)
    t.to_csv(out/'matched.csv',index=False)
    print(t[~t.alias].pivot(index=['noise','case'],columns='method',values='positive').round(4).to_string())
    print(t.pivot_table(index='noise',columns='method',values='z_error',aggfunc=lambda a:max(abs(a))).round(2).to_string())
if __name__=='__main__':run()
