"""Directional derivative verification on fixed, signed input perturbations."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from burg_attribution import amplitude,scale_band,decompose,CUTS
from rekernel import independent

def synthetic(seed):
    r=np.random.default_rng(seed)
    t=np.arange(840)*.001
    a=r.normal(size=(256,840))
    f=np.fft.rfftfreq(840,.001)
    x=np.fft.irfft(np.fft.rfft(a)/np.sqrt(1+(f/16)**2))
    x=x/x.std(-1,keepdims=True)
    for cycles in (10,20,67):
        x+=r.uniform(.1,1,size=(len(x),1))*np.sin(2*np.pi*t*cycles/.84+r.uniform(0,2*np.pi,size=(len(x),1)))
    return x

def high(x):
    mask=(np.fft.rfftfreq(840,.001)>=64)&(np.fft.rfftfreq(840,.001)<125)
    return np.log((abs(np.fft.rfft(x)[...,mask])**2).sum(-1))

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    x=synthetic(550001)
    a,f,c,low=decompose(x)
    shrink=np.array([np.mean([np.sqrt(independent(v[t:t+160],1)) for t in range(0,681,40)]) for v in x])
    checks=dict(max_forward=abs(shrink-a).max(),max_fourier=abs(f.sum(-1)-a).max(),
        max_cosine=abs(c.sum(-1)-a).max(),max_scale=abs(amplitude(x*3+82,False)-3*a).max())
    rows=[]
    for name,i in [('all',-1),('nominal',2),('beta',4),('high',6)]:
        lo,hi=(0,np.inf) if i==-1 else (CUTS[i],CUTS[i+1])
        def scaled(t):return scale_band(x,lo,hi,np.exp(t))
        h=1.e-4
        local=f[:,i] if i!=-1 else a
        numeric=(amplitude(scaled(h),False)-amplitude(scaled(-h),False))/(2*h)
        np.testing.assert_allclose(local,numeric,atol=1e-7,rtol=1e-6)
        upper=scaled(.25);lower=scaled(-.25)
        high_ratio=high(upper)-high(lower)
        expected=1. if i in (-1,6) else 0.
        np.testing.assert_allclose(high_ratio,expected,atol=1e-12)
        response=(amplitude(upper,False)-amplitude(lower,False))/(.5*a)
        rows.append(dict(group=name,n=len(a),log_high_ratio=high_ratio.mean(),relative_response=response.mean(),
                local=(local/a).mean(),sd_local=(local/a).std(ddof=1),positive=sum(response>0),
                finite_diff_max=abs(numeric-local).max(),**checks))
    out=pd.DataFrame(rows)
    out.to_csv(dest/'synthetic.csv',index=False)
    print(out.to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]))
