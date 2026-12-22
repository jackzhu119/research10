"""S243. Fixed audio clocks and native amplitudes extracted on disjoint paths."""
from pathlib import Path
import hashlib
import sys
import re
import numpy as np
import pandas as pd
from scipy.io import loadmat
from thapa_native import CHANNELS,CH,WINDOWS,ROOT,indices,table

NAMES=CHANNELS[:35]+CHANNELS[36:]
SAMPLE=indices(CH,NAMES)
CLOCK=np.arange(24)*.5
PHASE=['before','lead2','lead1','pre','move','reach']
def crop(x,end,fs):
    """end is the zero-based first excluded sample, possibly fractional."""
    if not np.isfinite(end):return None
    hi=int(np.ceil(end));lo=hi-fs//2
    if lo<0 or hi>x.shape[1]:return None
    return x[:,lo:hi].astype(np.float64)

def fixed(x,cue,fs):
    """No movement timing, future label, valid indicator or manual flag in inputs."""
    mu=np.full((len(CLOCK),len(x),5),np.nan)
    power=np.full(mu.shape[:2],np.nan)
    for j in range(len(CLOCK)):
        a=crop(x,cue-1+j*(fs//2),fs)
        if a is None:continue
        mu[j]=a.reshape(len(x),5,fs//10).mean(2)
        power[j]=np.log1p(a.var(axis=1))
    return mu,power

def native(x,cue,move,fs):
    center=np.full((len(PHASE),len(x)),np.nan)
    signal=np.full((*center.shape,fs//2),np.nan,dtype=np.float32)
    maxima=np.zeros(2)
    for j,end in enumerate([cue-1,move-1-fs,move-1-fs//2,move-1,move-1+fs//2,move-1+fs]):
        a=crop(x,end,fs)
        if a is None:continue
        center[j]=a.mean(axis=1)
        w=a-center[j,:,None]
        signal[j]=w
        err=np.max(abs(w-signal[j].astype(float)),axis=1)
        rel=err/np.maximum(np.max(abs(w),axis=1),np.finfo(float).tiny)
        maxima=np.maximum(maxima,[err.max(),rel.max()])
    return center,signal,maxima

def verify(s,rows,old):
    t=table(s)
    for k in ['run','trial','discard','reported','cue','move','end','manual']:
        np.testing.assert_allclose(rows[k],t[k],rtol=0,atol=1e-8,equal_nan=True)
    assert s['fs'] in [250,1000] and rows.fs.eq(s['fs']).all()
    np.testing.assert_equal(old['windows'],WINDOWS);np.testing.assert_equal(old['channels'],CH)
    np.testing.assert_equal(rows.trial.values,old['trial'])
    np.testing.assert_equal(rows.valid.values,old['valid'])

def extract(base,path,src):
    key=re.fullmatch('sub-([0-9]+)_ses-([0-9]+)_task-reachingandgrasping_eeg.mat',path.name)
    pid,day=map(int,key.groups())
    with open(path,'rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert path.stat().st_size==src['bytes'] and src['sha256']==digest
    f=base/'s234'/('p%02dd%02d'%(pid,day))
    rows=pd.read_csv(f.with_suffix('.csv'),float_precision='round_trip')
    assert rows.person.eq(pid).all() and rows.day.eq(day).all()
    s=loadmat(path,simplify_cells=True)['data']
    old=dict(np.load(f.with_suffix('.npz')))
    verify(s,rows,old)
    fs=int(s['fs'])
    ix=indices([str(v).strip()for v in s['channelName'].ravel()],NAMES)
    shape=(len(rows),len(CLOCK),len(ix))
    mu=np.full((*shape,5),np.nan)
    pp=np.full(shape,np.nan)
    center=np.full((len(rows),len(PHASE),len(ix)),np.nan)
    signal=np.full((*center.shape,fs//2),np.nan,dtype=np.float32)
    err=np.zeros(2)
    for run,seg in rows.groupby('run',sort=False):
        x=s['rawEEG'][run-1][ix]
        for row in seg.itertuples():
            i=row.Index
            mu[i],pp[i]=fixed(x,row.cue,fs)
            center[i],signal[i],r=native(x,row.cue,row.move,fs)
            err=np.maximum(err,r)
    assert err[1]<=np.finfo(np.float32).eps
    accepted=rows.discard.eq(0)&rows.ordered&rows.onehot
    if "valid_mat" in rows:np.testing.assert_equal(accepted.values,rows.valid_mat.values)
    use=accepted.values
    assert np.isfinite(pp[use]).all() and np.isfinite(mu[use]).all()
    assert np.isfinite(signal[use]).all()
    time=indices(PHASE,['before','pre','move','reach'])
    ref=[0,2,3,4]
    m=old['mu'][:,:,SAMPLE];p=old['power'][:,:,SAMPLE]
    np.testing.assert_allclose(mu[use,:2],m[use,:2],rtol=1e-14,atol=1e-10)
    np.testing.assert_allclose(pp[use,:2],p[use,:2],rtol=1e-14,atol=1e-10)
    z=signal[use][:,time].astype(float)
    de=np.log1p(z.var(-1))-p[use][:,ref]
    dm=(z.reshape(*z.shape[:-1],5,fs//10).mean(-1)+center[use][:,time,...,None])-m[use][:,ref]
    scale=np.maximum(1,abs(z).max(-1,keepdims=True))
    assert np.max(abs(de))<5e-7 and np.max(abs(dm)/scale)<5e-7
    d=base/'s243'
    destinations=[d/(f.name+'-'+suffix+'.npz') for suffix in ['audio','native']]
    np.savez_compressed(destinations[0],mu=mu,power=pp,fs=fs,run=rows.run,trial=rows.trial,cue=rows.cue,channels=NAMES,clock=CLOCK)
    np.savez_compressed(destinations[1],signal=signal,center=center,fs=fs,run=rows.run,trial=rows.trial,cue=rows.cue,move=rows.move,
                        channels=NAMES,phase=PHASE)
    meta=dict(person=pid,day=day,stem=f.name,fs=fs,slots=len(rows),valid=rows.valid.sum(),valid_mat=use.sum(),
          sample_error=err[0],relative_error=err[1],power_error=np.max(abs(de)),mean_scaled_error=np.max(abs(dm)/scale),
          audio_complete=np.isfinite(pp).all(axis=(1,2)).sum(),native_complete=np.isfinite(signal).all(axis=(1,2,3)).sum())
    for k,q in zip(['audio','native'],destinations):
        with open(q,'rb')as f:meta[k]=hashlib.file_digest(f,'sha256').hexdigest()
        meta[k+'_bytes']=q.stat().st_size
    return meta

def batch(base,source):
    dest=base/'s243';dest.mkdir(exist_ok=True)
    catalog=pd.read_csv(ROOT/'catalog/Thapa_session_hashes.csv')
    pins={Path(f['file']).name:f for f in catalog.to_dict('records')}
    checks=[extract(base,path,pins[path.name]) for path in sorted(source.rglob('*.mat'))]
    assert checks
    a=pd.DataFrame(checks)
    a.to_csv(dest/(source.name+'.csv'),index=False)
    print(source.name,len(a),'rows',a.slots.sum(),'valid',a.valid.sum(),'largest relative',a.relative_error.max(),
          'total bytes',a.native_bytes.sum()+a.audio_bytes.sum())

def complete(base):
    meta=pd.concat([pd.read_csv(p) for p in sorted((base/'s243').glob('Thapa-MAT-*.csv'))],ignore_index=True)
    assert len(meta)==49 and not meta.stem.duplicated().any()
    assert meta.valid.sum()==6778 and meta.valid_mat.sum()==6808
    for r in meta.itertuples():
        for i in ['audio','native']:
            p=base/'s243'/(r.stem+'-'+i+'.npz')
            with p.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==getattr(r,i)
            with np.load(p)as a:
                np.testing.assert_equal(a['channels'],NAMES)
                assert int(a['fs'])==r.fs
                if i=='audio':
                    assert set(a.files)=={'mu','power','fs','run','trial','cue','channels','clock'}
                    np.testing.assert_equal(a['clock'],CLOCK)
                    assert a['mu'].shape==(r.slots,len(CLOCK),len(NAMES),5)
                else:
                    np.testing.assert_equal(a['phase'],PHASE)
                    assert a['signal'].shape==(r.slots,len(PHASE),len(NAMES),r.fs//2)
    out=ROOT/'results/S243';out.mkdir(exist_ok=True)
    a=meta.groupby('fs').agg(recordings=('stem','size'),slots=('slots','sum'),valid=('valid','sum'),mat=('valid_mat','sum'),
        full_audio=('audio_complete','sum'),full_native=('native_complete','sum'),max_relative=('relative_error','max'),
        max_log_power_error=('power_error','max'),max_mu_error_scaled=('mean_scaled_error','max'),
        audio_bytes=('audio_bytes','sum'),native_bytes=('native_bytes','sum'))
    a.to_csv(out/'native_check.csv');print(a.to_string())
if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='complete':complete(base)
    else:batch(base,Path(sys.argv[2]))
