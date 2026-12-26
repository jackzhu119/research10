"""S296 noisy checks. Treatments have magnitude specified before adding errors."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from gain_orientation import residual,cubic,fifth,polar
out=Path(__file__).resolve().parents[1]/'results/S296'
def cases():
    y3=[0,1,2]*3
    return {'balanced':(y3,[1.]*9),'one_label':([0]*9,list(np.linspace(.25,2,9))),
        'two_alias':([0]*6+[1]*3,[2.]*6+[1.]*3),
        'two_varying':([0]*6+[1]*3,[1,2]*3+[1.]*3),
        'three_varying':([0]*6+[1]*2+[2],[2.]*6+[1.]*3),
        'skewed_gain':([0]*7+[1,2],[1.,2.,3.,1.,2.,3.,1.,1.,1.]),
        'three_equal_gain':([0]*7+[1,2],[1.]*9),'null':(y3,[0.]*9)}
def simulate(trials=40000,runs=40):
    rows=[]
    k=4;R=5;T=9
    rng=np.random.default_rng(5296)
    for name,(labels,g)in cases().items():
        signal=np.asarray(g)[:,None]*np.eye(k)[labels]
        z=residual(signal)
        for noise in ('gaussian_low','gaussian_unit','skew','cell_shared'):
            results=[]
            for _ in range(runs):
                b=trials//runs
                shift=3*(rng.normal(size=(b,R,1,k))+rng.normal(size=(b,R,T,1)))
                shape=(b,R,T,k)
                if noise=='gaussian_low':e=rng.normal(size=shape)*.25
                elif noise=='gaussian_unit':e=rng.normal(size=shape)
                elif noise=='skew':
                    scale=.65*(1+.5*np.eye(k)[labels])
                    e=(1-rng.exponential(size=shape))*scale
                else:
                    e=.4*rng.normal(size=shape)+.65*(1-rng.exponential(size=(b,1,T,k)))
                y=residual(signal+shift+e)
                m=y.mean(1)
                r3=polar(y[:,:3],3)
                r5=polar(y,5)
                results.append(np.column_stack([cubic(m),r3,fifth(m),r5]))
            vals=np.vstack(results)
            for j,key in enumerate(('raw3','cross3','raw5','cross5')):
                target=float(cubic(z)if j<2 else fifth(z))
                a=vals[:,j];se=a.std(ddof=1)/np.sqrt(len(a))
                rows.append(dict(case=name,noise=noise,method=key,target=target,n=len(a),mean=a.mean(),
                    sd=a.std(ddof=1),se=se,z_error=(a.mean()-target)/se,positive=(a>0).mean(),
                    q05=np.quantile(a,.05),q50=np.quantile(a,.5),q95=np.quantile(a,.95)))
    t=pd.DataFrame(rows);t.to_csv(out/'simulation.csv',index=False)
    print('independent max |z|',t[t.method.str.startswith('cross')&(t.noise!='cell_shared')].z_error.abs().max())
    print(t[(t.method.isin(['cross3','cross5']))&(t.noise=='gaussian_low')][['case','method','target','mean','sd','positive']].round(5).to_string(index=False))
    print(t[(t.method=='cross5')].pivot(index='case',columns='noise',values='positive').round(5).to_string())
if __name__=='__main__':simulate()
