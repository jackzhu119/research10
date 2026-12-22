"""Signal extraction on the real recording margins. No speed labels used."""
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.signal import firwin,butter,sosfiltfilt
from scipy.fft import fft,ifft,next_fast_len

GRID=np.arange(-2600,2001,5)
MARGIN=508
FULL=np.arange(-4100,3101)
BETA=['L','R','L_native','R_native','L_local','R_local','posterior','front','horizontal','EMG1','EMG2']
AUX=['L','R','L_local','R_local','front','EMG1','EMG2']
WAVE=['F8-F7','Fp2-Fp1']
COLUMNS=BETA+['hf_'+v for v in AUX]+WAVE
L=['C3','C1','FC3','FC1','CP3']
R=['C4','C2','FC4','FC2','CP4']
O=['O1','O2','Oz','PO3','PO4']
F=['Fp1','Fp2','Fpz','AF3','AF4']
def spatial(labels):
    """Create all linear maps in one go. Receive 64 scalp and two auxiliary channels."""
    if len(set(labels))!=66 or labels[-2:]!=['EMG1','EMG2']:raise ValueError('Verify channel list')
    def one(k):return np.eye(66)[labels.index(k)]
    avg=np.r_[np.ones(64)/64,0.,0.]
    def roi(group,ref=True):return np.array([one(k)-ref*avg for k in group])
    def local(key,neighbors):return (one(key)-roi(neighbors,False).mean(0))[None,:]
    groups=[roi(L),roi(R),roi(L,False),roi(R,False),
            local('C3',['C1','C5','FC3','CP3']),local('C4',['C2','C6','FC4','CP4']),roi(O),roi(F),
            roi(['F7'],False)-roi(['F8'],False),roi(['EMG1'],False),roi(['EMG2'],False)]
    count=np.array(list(map(len,groups)))
    return np.concatenate(groups,axis=0),np.cumsum(count)-count,count

def kernel(name):
    center,width=(21.5,10.125)if name=='beta' else (70.,26.625)
    k=firwin(1017,width,window='hamming',fs=1000.)
    n=np.arange(-MARGIN,MARGIN+1,dtype=float)
    return 2*k*np.exp(2j*np.pi*center*n/1000.)
@lru_cache(maxsize=8)
def freq(name,size):
    return fft(kernel(name),n=size)
def analytic(x):
    """Return only the region with full support, at 5-ms centers.
    With wrap overlap confined to the first L-1 outputs, N>=length(x)
    suffices for exact valid convolution of x with a length-L kernel."""
    n=x.shape[-1];size=next_fast_len(n)
    if n<1017:raise ValueError
    z=fft(x,n=size,axis=-1)
    for name in ('beta','high'):
        y=ifft(z*freq(name,size),axis=-1,overwrite_x=True)
        yield y[...,2*MARGIN:n:5]
def power(x,mat,first,count):
    # Apply spatial contrast at native rate then convolve.
    q=(x@mat.T).swapaxes(-1,-2)
    p=[]
    for j,z in enumerate(analytic(q)):
        energy=z.real*z.real+z.imag*z.imag
        a=np.add.reduceat(energy,first,axis=-2)/count[:,None]
        p.append(a if j==0 else a[:,[BETA.index(k)for k in AUX]])
    return np.concatenate(p,axis=1)
def process(rec,go,target,spat):
    raw=go[:,None]+FULL
    idx=np.clip(raw,0,rec.n-1)
    if np.any(go[:,None]+np.array([-3108,2508])!=idx[:,[992,6608]]):raise ValueError('FIR support')
    val=rec.samples(idx)
    z=rec.physical(val)
    p=power(z[:,992:6609,:],*spat)
    b=z[:,:,:64];b-=b.mean(2,keepdims=True)
    broad=sosfiltfilt(butter(4,[1.,40.],fs=1000.,btype='bandpass',output='sos'),b,axis=1)
    sub=broad[:,GRID+4100]
    wave=np.stack([sub[...,rec.names.index(a)]-sub[...,rec.names.index(b)] for a,b in [('F8','F7'),('Fp2','Fp1')]],1)
    checks=[]
    for i,t in enumerate(target-go):
        ix=(FULL>=t-500)&(FULL<=t+3500)
        a=np.max(abs(broad[i,ix,:]),axis=0);raw=val[i,ix]
        hits=((raw==-32768)|(raw==32767))
        checks.append(dict(max_uv=a.max(),flag=(a>300).any(),n_flag=(a>300).sum(),eeg_rails=hits[:,:64].sum(),
               emg_rails=hits[:,64:].sum(),any_eeg_rail=hits[:,:64].any(),any_emg_rail=hits[:,64:].any(),
               flat=(np.ptp(raw.astype(float),axis=0)==0).sum()))
    return np.concatenate([p,wave],axis=1),checks

def extract(base,pid,recs,d):
    out=base/'s255';out.mkdir(exist_ok=True)
    v=np.full((len(d),len(COLUMNS),len(GRID)),np.nan,dtype=np.float32)
    rows=[]
    for j,r in enumerate(recs):
        plan=spatial(r.names)
        target=d.index[d.segment.eq(j)&d.coverage].to_numpy()
        for h in range(0,len(target),6):
            ix=target[h:h+6]
            g=d.loc[ix]
            m,k=process(r,g.go.to_numpy(),g.target.to_numpy(),plan)
            if not np.all(np.isfinite(m)):raise ValueError('Nonfinite values')
            v[ix]=m
            for a,b in zip(ix,k):rows.append(dict(index=a,**b))
    if not np.array_equal(np.isfinite(v).all((1,2)),d.coverage):raise ValueError('Coverage')
    chk=d.join(pd.DataFrame(rows).set_index('index'))
    chk.to_csv(out/f'p{pid:02}.csv',index=False)
    np.savez_compressed(out/f'p{pid:02}.npz',columns=COLUMNS,grid=GRID,data=v)
    print('features',pid,int(d.coverage.sum()),'auto flags',int(chk.flag.sum()),'rails EEG/aux',
          int(chk.any_eeg_rail.sum()),int(chk.any_emg_rail.sum()),flush=True)
