"""S580. Chronological imagery with the original independent rest from Cho et al."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from functools import lru_cache
from zipfile import ZipFile
from io import BytesIO
import hashlib,json,sys,time
import numpy as np
import pandas as pd
from scipy.io import loadmat
from rest_sources import (BASE,ORIG,ROOT,CHANNELS,VIEWS,CHECK,store,signals,covs,
                          digest,baseline,tab,retrieve)

META=BASE/'s580meta'
RAW=BASE/'s580raw'
MAN=ORIG/'R10-0219.json'
IDX=META/'nm000245-manifest.json'
TICKS=META/'cho/trial_sequence.zip'
N=3584
FS=512
MARK=1023


@lru_cache(None)
def sources():
    assert digest(MAN)=='4da87fd4e48b7ad3c8e72819a9d01c2c9ee1f761d695d61076c29ed1ac4e95c0'
    assert digest(IDX)=='728b254981ca39a5ff3dfa83f955bfd9d9ca06d15a936c20d403706dddc9437b'
    m=json.loads(MAN.read_bytes())
    assert m['channels']==CHANNELS and m['cue_sample_0based']==MARK
    folder={q['file']:q for q in m['source_files']}
    npz={q['subject']:q for q in m['shards']}
    assert digest(TICKS)==folder[TICKS.name]['sha256']
    names,=list((META/'meta/nm000245').rglob('*channels.tsv'))
    assert digest(names)=='9998e7e281704120fdbf6100866c930c76f0c4464501ffd35768f49a4b890735'
    chan=pd.read_csv(names,sep='\t').name.str.upper().tolist()[:64]
    j=[chan.index(k)for k in CHANNELS]
    ids={}
    for raw in json.loads(IDX.read_bytes()):
        if not raw['path'].endswith('.mat'):continue
        f=Path(raw['path']).name;q=folder[f]
        p=int(f[1:3])
        assert f==f's{p:02d}.mat' and raw['size']==q['bytes']and raw['checksum']==q['sha256']
        assert raw['checksum_algorithm']=='sha256'
        ids[p]=dict(dataset='cho',file=f,bytes=q['bytes'],url=q['url'],identity='sha256:'+q['sha256'],
                    md5=q['md5'],other=raw['bytes_url'])
    assert len(ids)==len(npz)==52
    return ids,npz,j


def obtain(p):
    row=sources()[0][p]
    f=RAW/'cho'/row['file']
    for it in range(4):
        try:
            out=retrieve((RAW,dict(row,url=row['other'] if it%2 else row['url'])))
            break
        except OSError:
            if it==3:raise
            time.sleep(7)
    assert 'sha256:'+out['sha256']==row['identity']
    with f.open('rb')as fp:assert hashlib.file_digest(fp,'md5').hexdigest()==row['md5']
    return p


def sequence(p,n):
    with ZipFile(TICKS)as z:
        a=loadmat(BytesIO(z.read(f's{p}_trial_sequence_v1.mat')),simplify_cells=True)['trial_sequence']
    u=[a['imagery_'+t].astype(int)for t in ('left','right')]
    assert all(len(x)==n and np.min(np.diff(x))>0 for x in u)
    t=np.concatenate(u);idx=np.argsort(t)
    assert np.all(np.diff(t[idx])>0)
    return idx,(idx>=n).astype(np.int8),t[idx]


def derive(p):
    ids,shards,j=sources();m=ids[p];s=shards[p]
    f=RAW/'cho'/m['file']
    assert 'sha256:'+digest(f)==m['identity']
    a=loadmat(f,simplify_cells=True,variable_names=['eeg'])['eeg']
    n=int(a['n_imagery_trials'])
    assert n*2==s['trials']and a['srate']==FS and len(a['rest'])==68 and a['rest'].shape[1]>=21*FS
    np.testing.assert_array_equal(a['frame'],[-2000,5000])
    np.testing.assert_array_equal(np.flatnonzero(a['imagery_event']),MARK+np.arange(n)*N)
    u,y,t=sequence(p,n)
    sides=[a['imagery_'+side][j]for side in ('left','right')]
    assert all(z.shape==(14,n*N)for z in sides)
    x=np.concatenate(sides,axis=1).reshape(14,n*2,N).transpose(1,0,2)[u]
    assert x.dtype.str==s['dtype']
    assert sha256(x.tobytes(order='C')).hexdigest()==s['native_sha256']
    assert np.isfinite(x).all()
    b=a['rest'][j];rest=baseline(b,FS)
    z,fs=signals(x[:,:,:MARK+FS],FS)
    assert fs==FS
    pre=covs(z[:,:,MARK-fs:MARK]);task=covs(z[:,:,MARK:])
    info=dict(dataset='Cho',phase='MI',visit=1,fs=FS,rest_samples=b.shape[1],
        first_sequence=int(t[0]),last_sequence=int(t[-1]),ordered=int(len(t)),
        original_values=int(x.size),original_sha=m['identity'][7:],checked_wave=s['native_sha256'],
        artifact_flags=int(s['n_flagged']))
    store(f'cho-{p:02d}',info,y,task=task,pre=pre,rest=rest,ordinal=np.arange(1,len(y)+1))
    print('checked',p,n*2,'rest',b.shape[1],flush=True)


def batch(lo,hi):
    sources()
    with ThreadPoolExecutor(4)as ex:assert list(ex.map(obtain,range(lo,hi+1)))==list(range(lo,hi+1))
    with ProcessPoolExecutor(2)as ex:list(ex.map(derive,range(lo,hi+1)))


def crosscheck(tag,count):
    records=[]
    for i in range(1,count+1):
        k=f'{tag}-{i:02d}'
        r=json.loads((CHECK/(k+'.json')).read_text())
        for a,b in [('inputs','inputs'),('labels','truth')]:
            assert digest(VIEWS/a/(k+'.npz'))==r[b]
        assert r['key']==k
        records.append(r)
    t=pd.DataFrame(records)
    u=dict(dataset=t.dataset.iloc[0],people=len(t),imagery=int(t.events.sum()),left=int(t.left.sum()),right=int(t.right.sum()),
           seal=sha256(''.join(t.inputs+t.truth).encode()).hexdigest())
    return t,u


def seal():
    t,u=crosscheck('cho',52)
    v=dict(**u,raw_values=t.original_values.sum(),flags=t.artifact_flags.sum(),
           min_rest_samples=t.rest_samples.min(),max_rest_samples=t.rest_samples.max(),
           legacy_waveforms=t.checked_wave.nunique(),mat_files=t.original_sha.nunique())
    assert v['raw_values']==527851520 and u['imagery']==10520 and v['mat_files']==52
    tab(580,'source',[v]);print(v)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:batch(*map(int,sys.argv[1:]))
