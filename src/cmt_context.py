"""Drive replay. Export only type/time to the blind clock stage.
Also extract short-record and contextual band coefficients using the
independently registered S254b analysis set (not a new timing decision).
"""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd
from cmt_edf import open_recording
from cmt_schedule import ROOT

PHASES=['before','ready','early','late']
START=np.array([-2600,-500,0,500])
COLUMNS=['C3','CAR','local','Fp1','lateral','aux']
Q=500;IX=np.arange(7,50)
def transform(x):
    """DC and Nyquist excluded, so these units sum to squared RMS."""
    return np.fft.rfft(x,axis=-1)[...,IX]*(np.sqrt(2)/Q)
def project(x):
    if x.shape[-1]!=2500:raise ValueError('Wrong support')
    f=np.fft.rfftfreq(2500,d=.001)
    b=np.fft.rfft(x,axis=-1)
    res=[]
    for l,h in [(0,14),(14,32),(32,100),(100,501)]:
        m=(f>=l)&(f<h)
        v=np.fft.irfft(b*m,n=2500,axis=-1)[...,1000:1500]
        res.append(transform(v))
    crop=x[...,1000:1500]
    raw=transform(crop);u=np.stack(res,axis=-2)
    err=np.max(abs(u.sum(axis=-2)-raw))
    if err>1.e-7:raise ArithmeticError('reconstruction')
    r=np.arange(Q)-(Q-1)/2
    stats=np.stack([(crop[...,-1]-crop[...,0])/(Q-1),(crop@r)/(r@r),
                    np.linalg.norm(np.diff(crop,n=2,axis=-1),axis=-1)],axis=-1)
    return u.astype('complex64'),transform(crop*np.hanning(Q)).astype('complex64'),stats.astype('f'),err
def weights(names):
    def unit(k):return np.eye(66)[names.index(k)]
    c=unit('C3');ca=c-np.r_[np.ones(64)/64,0.,0.]
    local=c-sum(unit(k)for k in ['C1','C5','FC3','CP3'])/4
    return np.array([c,ca,local,unit('Fp1'),unit('F7')-unit('F8'),unit('EMG1')])
def gather(rec,g):
    w=weights(rec.names)
    parts=[];tapers=[];stats=[];rails=[];err=0.
    for j in range(0,len(g),6):
        times=g.go.values[j:j+6,None,None]+START[None,:,None]+np.arange(-1000,1500)
        raw=rec.samples(times)
        hits=((raw==-32768)|(raw==32767))
        # Only a diagnostic. No physical inference about the auxiliary channel.
        bad=np.any(hits,axis=-2).astype(float)@np.abs(w).T
        rails.append(bad>0)
        x=(rec.physical(raw)@w.T).swapaxes(-1,-2)
        a,b,c,e=project(x)
        parts.append(a);tapers.append(b);stats.append(c);err=max(err,e)
    return [np.concatenate(v) for v in [parts,tapers,stats,rails]],err
def replay(base,code,ids):
    clocks=base/'s257';signals=base/'s258'
    clocks.mkdir(exist_ok=True);signals.mkdir(exist_ok=True)
    d=pd.read_csv(base/'s254/paired.csv')
    cat=pd.read_csv(ROOT/'catalog/CMT_edf_ids.csv').set_index('file')
    ref=pd.concat([pd.read_csv(p)for p in (base/'s254').glob('??.file')]).set_index('file')
    for pid in ids:
        files=sorted((base/'restore'/code/f'CMT-{pid:02}').rglob('*.edf'))
        old=d[(d.person==pid)&d.linked];data=[];saved=[];anchor=[];err=0.
        assert len(files)==len(ref[ref.person==pid])
        for j,f in enumerate(files):
            path=str(f.relative_to(base/'restore'/code/f'CMT-{pid:02}'))
            with f.open('rb')as inp:
                if hashlib.file_digest(inp,'sha256').hexdigest()!=cat.loc[path,'clean_sha256']:raise IOError('Digest')
            rec=open_recording(f)
            assert np.all([rec.checks[k]==ref.loc[path,k] for k in ['records','samples','annotations','task','unknown']])
            a=rec.events
            anchor.append(pd.DataFrame(dict(person=pid,segment=j,sample=a[:,0],kind=a[:,1]//10,held_digit=a[:,1]%10)))
            g=old[old.segment==j]
            if not len(g):continue
            assert np.isin(g.go,a[:,0]).all()
            values,e=gather(rec,g)
            data.append(values);saved.extend(g.index)
            err=max(err,e)
        np.testing.assert_array_equal(saved,old.index)
        A,B,C,D=[np.concatenate(x,axis=0) for x in zip(*data)]
        if not np.isfinite(A).all():raise ValueError('overflow')
        np.savez_compressed(signals/f'c{pid:02}.npz',keys=np.asarray(saved),channels=COLUMNS,phases=PHASES,
                           parts=A,hann=B,stats=C,rails=D,error=err)
        q=pd.concat(anchor,ignore_index=True)
        q.to_csv(clocks/f'p{pid:02}.anchors',index=False)
        print(pid,len(files),len(q),len(old),'max conservation error',round(err,13),flush=True)

if __name__=='__main__':replay(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3].split(','))))
