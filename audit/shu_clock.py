"""Pilot alignment: no estimation of EEG performance, no hand-conditioned signal comparisons.
Find the raw timestamp corresponding to the start of a released 250 Hz epoch
by fourier cross-correlation with its bandpass waveform, without inferring
the preprocessing channel order. Validate the header decoder independently.
"""
import numpy as np,pandas as pd
from scipy.signal import butter,sosfiltfilt
from scipy.io import loadmat
from scipy.fft import rfft,irfft,next_fast_len
from shu_archive import META,PILOT,BASE,ROOT,SITES,sha,table,markers,tab
from zheng_source import decode


def header(h):
    assert h[:8]==b'\xffBIOSEMI'and int(h[184:192])==16640 and int(h[252:256])==64 and float(h[244:252])==1.
    C=64
    def block(i,k,func=float):
        return np.array([func(h[256+i*C+j*k:256+i*C+j*k+k].decode('latin1').strip())for j in range(C)])
    labels=[s.strip().upper()for s in block(0,16,str)]
    assert len(set(labels))==64
    cols=np.array([labels.index(s)for s in SITES])
    rate=block(216,8,int);lo=block(104,8);hi=block(112,8)
    a=block(120,8,int);b=block(128,8,int);units=block(96,8,str)
    assert np.all(rate==1000)and np.all(b>a)and np.all(hi>lo)
    assert len(set(units[cols]))==1 and units[cols[0]]in ['?V','uV','µV']
    scale=(hi-lo)/(b-a);zero=lo-a*scale
    return int(h[236:244]),cols,scale[cols],zero[cols]


def pilot(g):
    f=PILOT/f'c{g}.bdf'
    with f.open('rb')as b:h=b.read(16640)
    assert h==(META/f'{g}C.header').read_bytes()
    n,cols,scale,zero=header(h)
    assert f.stat().st_size==16640+192000*n
    buf=np.memmap(f,dtype='u1',mode='r',offset=16640,shape=(n,64,1000,3))
    ref=np.concatenate([decode(buf[:,j,:,:]).reshape(1,-1)for j in cols],0)
    import mne
    obj=mne.io.read_raw_bdf(str(f),verbose='ERROR',preload=False,stim_channel=None)
    names=[n.upper()for n in obj.ch_names]
    assert [names.index(s)for s in SITES]==list(cols)
    v=obj.get_data(picks=cols.tolist())
    assert obj.n_times==1000*n and obj.info['sfreq']==1000
    native=ref*scale[:,None]+zero[:,None]
    mne_err=float(np.max(abs(native-v*1.e6)))
    raw_err=float(np.max(abs(native-v)))
    assert min(raw_err,mne_err)<1.e-6,(raw_err,mne_err)
    del v
    evt=(META/f'{g}C.evt.bdf').read_bytes()
    t,y=markers(evt)
    use=np.isin(y,[1,2,3])
    q=loadmat(PILOT/f'c{g}.mat',simplify_cells=True)
    np.testing.assert_array_equal(q['labels'],y[use])
    t=t[use]
    match=q['data'].transpose(2,0,1)
    assert match.shape==(len(t),58,1000)
    # Independent same-clock registration for each half of each pilot.
    x=native[[0,2,5]]-native[[1,4,6]]
    x=sosfiltfilt(butter(4,[8,30],fs=1000,btype='bandpass',output='sos'),x)
    x/=np.median(np.std(x.reshape(3,-1,1000),axis=-1),axis=-1)[:,None]
    rows=[]
    for split,ix in enumerate(np.array_split(np.arange(len(t)),2)):
        total=0
        # correlation lag from -2 seconds through +4 seconds relative to trigger
        index=np.arange(-2000,8000,4)
        w=next_fast_len(len(index)+1000)
        for j in range(0,len(ix),10):
            a=ix[j:j+10]
            A=x[:,t[a,None]+index].transpose(1,0,2)
            B=match[a].astype(float)
            B=sosfiltfilt(butter(4,[8,30],fs=250,btype='bandpass',output='sos'),B)
            B/=np.maximum(B.std(2,keepdims=True),1.e-12)
            AA=rfft(A,n=w)
            BB=rfft(B,n=w)
            total+=np.einsum('bxf,byf->xyf',AA,np.conjugate(BB))
        scores=irfft(total,n=w)[...,:1501]/(len(ix)*1000)
        profile=np.mean(np.square(scores),axis=(0,1))
        k=int(profile.argmax())
        rows.append(dict(group=g,half=split+1,matches=len(ix),best_ms=k*4-2000,peak=profile[k],at_trigger=profile[500],
            at_1500=profile[875],verified_samples=ref.size if not split else 0,
            parser_error=min(raw_err,mne_err),labels=len(ix),mne_multiplier=1.e6 if mne_err<raw_err else 1.,
            bdf_sha=sha(f),derivative_sha=sha(PILOT/f'c{g}.mat')))
        print('alignment',g,split+1,k*4-2000,profile[k],profile[500],profile[875],flush=True)
    return rows


if __name__=='__main__':
    tab(633,'pilot',[r for g in (2,3)for r in pilot(g)])
