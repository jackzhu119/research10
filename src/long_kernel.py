"""Use the same recursive solver under separately specified acquisition supports."""
from pathlib import Path
from functools import lru_cache
import ctypes,subprocess,tempfile,json
import numpy as np
from rekernel import independent
from stieger_eeg import digest
from long_window_source import records

@lru_cache(maxsize=16)
def native(width):
    if type(width)!=int or width<17 or width>4096:raise ValueError('Bad support')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'burg.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',f'-DR10_WINDOW={width}',
                        str(Path(__file__).with_name('burg.cpp')),'-o',str(path)],check=True)
        lib=ctypes.CDLL(str(path))
    fn=lib.evaluate_burg
    ptr=lambda k:np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr('float32'),ptr('int64'),ctypes.c_int,ctypes.c_int,ptr('float64')]
    fn.restype=None
    return fn

def power(wave,end,width,detrend):
    a=np.ascontiguousarray(wave,dtype='f')
    e=np.asarray(end,dtype=np.int64)
    if a.ndim!=2 or e.ndim!=1 or detrend not in (1,2) or np.min(e)<width or np.max(e)>a.shape[1]:
        raise ValueError('Bad samples')
    index=np.ascontiguousarray(e[:,None]-width+np.arange(len(a),dtype=np.int64)*a.shape[1])
    f=np.empty(index.shape)
    native(width)(a,index,index.size,detrend,f)
    if not np.all(np.isfinite(f)&(f>0)):raise ValueError('Undefined spectral estimate')
    return f

def active(start,n):
    i=np.repeat(np.arange(len(n)),n)
    rel=np.arange(len(i))+1-np.r_[0,np.cumsum(n)[:-1]][i]
    return start[i]+40*rel

@lru_cache(maxsize=1)
def table():return records()

def streams(folder,b):
    t=table()
    keep=(t.person==b.person)&(t.session==b.visit)&(t.axis==b.axis)&(t.task==b.task)
    block=t[keep].sort_values('native_run')
    assert len(block)==3
    for j,r in enumerate(block.itertuples(),1):
        f=folder/Path(r.source).with_suffix('.npz').name
        rec=json.loads(f.with_suffix('.json').read_text())
        assert rec['sha256']==r.sha256 and rec['derived']==digest(f)
        with np.load(f) as z:
            n=z['n'];start=z['start']
            np.testing.assert_array_equal(n,b.n[b.run==j])
            yield z['wave'],start,n

def estimate(rows,weights,width,det):
    ix=np.flatnonzero(weights!=0)
    best=0.;pieces=[]
    for j,(wave,start,n) in enumerate(rows):
        end=active(start,n)
        f=power(wave[ix],end,width,det)
        jj=j%len(ix);h=end[len(end)//2]
        independent_power=independent(wave[ix[jj],h-width:h],det)
        difference=abs(f[len(end)//2,jj]/independent_power-1)
        best=max(best,difference)
        assert difference<1.e-7
        pieces.append(f)
    return np.concatenate(pieces),weights[ix],best
