"""Brute-force identities and controlled violations for S291."""
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd
from orientation import *
dst=Path(__file__).resolve().parents[1]/'results'/'S291'

def check():
    rows=[]
    for k in range(3,8):
        L=Lmat(k);c,d=mass(k)
        e=np.array([geometry(k,t) for t in permutations(range(k))])
        def cube(u):
            # Sum over all assignments, including every coordinate.
            return np.einsum('ij,ik->ijk',u,u).reshape(len(u),-1).T@u
        q=e.T@e/len(e)
        m=cube(e)/len(e)
        error2=np.abs(q-L/c).max()
        error3=np.abs(m-cube(L)/d).max()
        assert error2<1.e-11 and error3<1.e-11
        rows.append(dict(k=k,permutations=len(e),coordinates=m.size,mass2=c,mass3=d,
             check2=error2,check3=error3))
    t=pd.DataFrame(rows);t.to_csv(dst/'tensor.csv',index=False)
    print(t.to_string(index=False),flush=True)

def simulate():
    rng=np.random.default_rng(6291)
    k=5;c,d=mass(k)
    truth=geometry(k,np.arange(k))
    rows=[]
    for n in (3,8):
        for name in ('gaussian','skew','reverse','weak','shared','null'):
            amp=0. if name=='null' else -.7 if name=='reverse'else .35 if name=='weak'else .7
            expect2=amp**2*c;expect3=amp**3*d
            stats=[]
            for _ in range(40):
                b=2500
                offsets=5*(rng.normal(size=(b,k,1))+rng.normal(size=(b,1,k))).reshape(b,-1)
                observed=(offsets+amp*truth)[...,None]
                # Vary both scale across and within cells and the skew
                # across runs. Skewed errors are independent except 'shared'.
                scale=(.9+.4*(truth<0))[:,None]*np.linspace(.6,1.4,n)
                if name=='gaussian':
                    err=rng.normal(size=(b,k*k,n))*scale
                elif name=='shared':
                    err=.5*rng.normal(size=(b,k*k,n))+.6*(1-rng.exponential(size=(b,k*k,1)))
                else:
                    err=(1-rng.exponential(size=(b,k*k,n)))*scale
                m=scalar(observed+err)
                stats.append(np.column_stack([m.raw_power,m.power,m.raw_vector,m.vector]))
            s=np.vstack(stats)
            for i,method in enumerate(('raw2','corrected2','raw3','corrected3')):
                v=s[:,i];target=expect3 if i>=2 else expect2
                rows.append(dict(name=name,repeats=n,draws=len(s),method=method,target=target,mean=v.mean(),
                    sd=v.std(ddof=1),se=v.std(ddof=1)/np.sqrt(len(v)),positive=np.mean(v>0),
                    z_error=(v.mean()-target)/v.std(ddof=1)*np.sqrt(len(v))))
    t=pd.DataFrame(rows);t.to_csv(dst/'simulation.csv',index=False)
    print(t[(t.repeats==3)&t.method.str.endswith('3')].round(5).to_string(index=False))
    print('worst corrected z for independent trials',t[t.method.str.startswith('corrected')&(t.name!='shared')].z_error.abs().max())
if __name__=='__main__':check();simulate()
