"""Direct Stieger v1 sensor-to-update reader, without recovered S8 or S72 caches.
Only the timing, signal, native trial codes, and cursor required for a local test
are accessed. The two S96 corrections are content-keyed, with a nominal option.
"""
from functools import lru_cache
from pathlib import Path
import ctypes,csv,hashlib,json,subprocess,tempfile
import numpy as np
from scipy.io import loadmat
from native_signal import spectrum
from public_files import ROOT,rows

@lru_cache(maxsize=1)
def binding64():
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'amplitude.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_name('burg.cpp')),
                        '-o',str(target)],check=True)
        fn=ctypes.CDLL(str(target)).evaluate_f64
    ptr=lambda k:np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr('float64'),ptr('int64'),ctypes.c_int,ctypes.c_int,ptr('float64')]
    fn.restype=None
    return fn

def double_power(wave,ends,mode):
    if mode not in (1,2):raise ValueError('Use mean or linear detrending')
    z=np.ascontiguousarray(wave,dtype=float)
    ix=np.ascontiguousarray(ends,dtype=np.int64)
    if (z.ndim!=2 or not len(ix) or ix.ndim!=1 or ix.min()<160 or ix.max()>z.shape[1]
        or len(ix)*len(z)>=2**31 or not np.array_equal(ix,ends)):raise ValueError('Window outside input')
    loc=ix[:,None]-160+np.arange(len(z))*z.shape[1]
    out=np.empty(loc.shape)
    binding64()(z,loc,loc.size,mode,out)
    if not np.isfinite(out).all() or out.min()<=0:raise ArithmeticError('Singular Burg estimate')
    return out

@lru_cache(maxsize=1)
def ledger():
    with (ROOT/'results/S72/source/Stieger.csv').open() as f:
        return {r['source']:r for r in csv.DictReader(f)}
@lru_cache(maxsize=1)
def repairs():
    with (ROOT/'results/S96/corrections.csv').open() as f:
        return {r['sha256']:r['right'] for r in csv.DictReader(f)}

def weights(labels,policy):
    if policy not in ('native','C6->omit','FC4->F4'):raise ValueError('Unsupported projection')
    lp=np.zeros((2,len(labels)))
    for j,(main,neigh) in enumerate([('C3','C1 C5 FC3 CP3'),('C4','C2 C6 FC4 CP4')]):
        lp[j,labels.index(main)]=1.
        for s in neigh.split():
            if s=='C6' and policy=='C6->omit':continue
            if s=='FC4' and policy=='FC4->F4':s='F4'
            lp[j,labels.index(s)]=-.25
    return lp

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path,source=None,nominal=False):
    """Read a single file and return native trial keys, first positions and double amplitudes."""
    path=Path(path);name=source or path.name
    m=ledger()[name]
    if path.stat().st_size!=int(m['bytes']) or sha(path)!=m['sha256']:raise ValueError('Original identity mismatch')
    policy='native' if nominal else repairs().get(m['sha256'],'native')
    b=loadmat(path,variable_names=['BCI'],squeeze_me=True,struct_as_record=False)['BCI']
    labels=[str(z).upper() for z in b.chaninfo.label]
    if b.SRATE!=1000 or len(set(labels))!=62 or len(b.TrialData)!=int(m['n']):raise ValueError('Wrong release')
    mat=weights(labels,policy);use=np.flatnonzero((mat!=0).any(0))
    n=np.array([(int(r.resultind)-4001)//40 for r in b.TrialData])
    if n.sum()!=int(m['updates']) or not np.all((n>=1)&(n<=151)):raise ValueError('Invalid trial lengths')
    width=120+40*n
    wave=np.empty((2,width.sum()))
    keys=[];first=[];knot=[]
    base=0
    for i,(raw,t,r,x,y) in enumerate(zip(b.data,b.time,b.TrialData,b.positionx,b.positiony,strict=True)):
        end=4000+40*n[i]
        assert len(t)==len(x)==len(y)==raw.shape[1] and r.resultind==end+1
        assert t[4000]==2000 and np.array_equal(t,np.arange(len(t))-2000)
        wave[:,base:base+width[i]]=mat[:,use]@np.asarray(raw[use,3880:end],float)
        base+=width[i]
        u=0 if np.isnan(r.targethitnumber) else int(r.targethitnumber)
        keys.append((i,int(r.tasknumber),int(r.runnumber),int(r.trialnumber),int(r.targetnumber),u,40*n[i],int(r.artifact)))
        first.append([x[4039],y[4039]])
        knot.append(np.column_stack([x[4039:end:40],y[4039:end:40]])*4095.)
    dtype=str(b.data[0].dtype)
    del b
    keys=np.asarray(keys,int)
    start=np.r_[0,width.cumsum()[:-1]]+120
    end=np.repeat(start,n)+40*(np.arange(n.sum())-np.repeat(np.r_[0,n.cumsum()[:-1]],n)+1)
    assert len(end)==int(m['updates']) and end[-1]==wave.shape[1]
    power=np.empty((len(end),2));err=[]
    for task,mode in [(1,2),(2,1),(3,1)]:
        ix=np.repeat(keys[:,1]==task,n)
        power[ix]=double_power(wave,end[ix],mode)
        ii=np.flatnonzero(ix)[np.linspace(0,ix.sum()-1,12,dtype=int)]
        windows=wave[:,end[ii,None]+np.arange(-160,0)]
        ref=spectrum(windows,'mean' if mode==1 else 'linear')
        err.extend(abs(power[ii]-ref.T).ravel()/power[ii].ravel())
    assert max(err)<1.e-7
    amp=np.sqrt(power)
    info=dict(source=name,sha256=m['sha256'],bytes=int(m['bytes']),trial_count=len(keys),updates=len(end),
              dtype=dtype,projection=policy,witnesses=len(err),max_relative=float(max(err)))
    return dict(keys=keys,first=np.array(first)*4095.,amp=amp,knots=np.concatenate(knot)),info
