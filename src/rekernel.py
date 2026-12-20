"""S21. Physically constrained calibration and conditional controller diagnostics."""
from pathlib import Path
import sys,ctypes,subprocess,tempfile
from functools import lru_cache
import numpy as np
import pandas as pd
from null_projection import split
from stats_common import describe,holm

@lru_cache(maxsize=2)
def compiled(triad=False):
    with tempfile.TemporaryDirectory() as temp:
        target=Path(temp)/'burg.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-fopenmp','-shared',str(Path(__file__).with_name('burg.cpp')),'-o',str(target)],check=True)
        lib=ctypes.CDLL(str(target))
    fn=lib.evaluate_triad if triad else lib.evaluate_burg
    ptr=lambda k:np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr('float32'),ptr('int64'),ctypes.c_int,ctypes.c_int,ptr('float64')]
    fn.restype=None
    return fn
def burg(data,idx,mode):
    assert mode in (0,1,2,3) and idx.min()>=0 and idx.max()+160<=data.size
    idx=np.ascontiguousarray(idx,dtype=np.int64)
    out=np.empty(idx.shape)
    compiled()(np.ascontiguousarray(data,dtype='float32'),idx,idx.size,mode,out)
    return out

def independent(signal,mode,center=12.):
    # Shrinking arrays, independent update and complex frequency evaluation.
    x=np.array(signal,float)
    t=np.linspace(-1,1,len(x))
    if mode==2:x-=np.polyval(np.polyfit(t,x,1),t)
    elif mode==1:x-=x.mean()
    f=b=x
    coefficients=np.ones(1);energy=np.mean(x*x)
    for _ in range(16):
        u=f[1:];v=b[:-1]
        k=-2*(u@v)/(u@u+v@v)
        f,b=u+k*v,v+k*u
        coefficients=np.r_[coefficients,0]+k*np.r_[0,coefficients[::-1]]
        energy*=1-k*k
    freqs=np.linspace(center-1.4,center+1.4,15)
    h=np.abs(np.polynomial.polynomial.polyval(np.exp(-2j*np.pi*freqs/1000),coefficients))**2
    return (energy/h).mean()*6/1000

def verify():
    x=np.random.default_rng(127).normal(size=(40,160)).astype('float32')
    x[20:]+=np.arange(160)*.47
    for mode in range(3):
        u=burg(x,160*np.arange(len(x)),mode)
        v=np.array([independent(a,mode) for a in x])
        np.testing.assert_allclose(u,v,rtol=1e-8,atol=1e-10)
def read(base,p,v):
    f=f'V{v:02d}/S{p:02d}.npz'
    with np.load(base/'central'/f) as a,np.load(base/'knots'/f) as z:
        np.testing.assert_array_equal(a['keys'],z['keys'])
        return a['keys'],a['lap'],z['points']
def windows(k,data,mode,first,last):
    # q[:,j-first] uses EEG exclusive end at feedback + j*40 ms.
    n,c,t=data.shape
    h=np.arange(first,last+1)*40
    j=4000+h[None,:]-160
    end=4001+k[:,6,None]
    ok=(j>=0)&(j+160<=end)&(j+160<=t)
    i,z=np.where(ok)
    offsets=(i[:,None]*2+np.arange(2))*t+j[0,z,None]
    q=np.full((n,len(h),2),np.nan)
    q[i,z]=burg(data,offsets,mode)
    return q

def components(power,kind):
    x=np.sqrt(power) if kind=='amplitude' else power
    return np.stack([x[:,:,1]-x[:,:,0],-x.sum(2)],axis=2)

def centered(a,mask):
    num=np.maximum(mask.sum(1,keepdims=True),1)
    z=np.where(mask,a,0.)
    return np.where(mask,z-z.sum(1,keepdims=True)/num,0.)
def corr(x,y,mask):
    ok=mask&np.isfinite(x)&np.isfinite(y)
    ok &= (ok.sum(1)>=2)[:,None]
    u,v=centered(x,ok),centered(y,ok)
    r=np.sum(u*v)/np.sqrt(np.sum(u*u)*np.sum(v*v))
    return r,int(ok.sum()),int(ok.any(1).sum())
def pilot(base,out):
    verify()
    tr=split()[0][:3]
    assert tr==[3,5,6]
    data=[]
    for p in tr:
        k,w,z=read(base,p,5)
        increments=np.diff(z[:,:26],axis=1)*4095
        for name,mode in [('none',0),('mean',1),('linear',2)]:
            q=windows(k,w,mode,-2,28)
            for kind in ['amplitude','power']:
                x=components(q,kind)
                for d in [0,1]:
                    selected=((k[:,1]==d+1)|(k[:,1]==3))[:,None]
                    # Common-support comparison for every clock convention.
                    keep=selected&np.isfinite(q[:,6:31]).all(2)&np.isfinite(increments[:,:,d])
                    for shift in range(-3,4):
                        s=3+shift
                        r,n,nt=corr(x[:,s:s+25,d],increments[:,:,d],keep)
                        data.append(dict(person=p,axis='xy'[d],trend=name,representation=kind,lag_ms=40*shift,updates=n,trials=nt,r=r))
    tab=pd.DataFrame(data)
    assert tab.r.notna().all() and (tab.groupby(['person','axis']).updates.nunique()==1).all()
    a=tab.pivot_table(index=['trend','representation','lag_ms'],columns='axis',values='r')
    a['mean_r']=(a.x+a.y)/2
    a=a.sort_values('mean_r',ascending=False)
    out.mkdir(exist_ok=True,parents=True)
    a.to_csv(out/'pilot.csv')
    tab.groupby(['axis'])[['updates','trials']].agg(['min','max']).to_csv(out/'pilot_support.csv')
    print(a.head(10).round(5).to_string())
if __name__=='__main__':pilot(Path(sys.argv[1]),Path(sys.argv[2]))
