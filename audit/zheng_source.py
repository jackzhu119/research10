"""Zheng et al. (2020), NEMAR CC BY 4.0. Pinned native BDF inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,sys,re,os,time,json
import requests
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from clinical_sources import rows,gitid
from external_sources import retrieve,checked
from rotation_decomposition import save
from typing_packets import digest

ID='nm000205'
META=BASE/'s526meta'/ID
STAGE=BASE/'s533stage'
STORE=BASE/'s533data'


def ids(r):
    m=re.fullmatch(r'sub-(\d+)_ses-(\d+)_task-p300_run-(\d+)_eeg.bdf',Path(r['file']).name)
    if not m:raise ValueError('filename')
    return tuple(map(int,m.groups()))


def manifest():
    a=rows(ID)
    for r in a:
        f=META/r['file']
        if f.is_file():
            assert r['identity']=='gitblob:'+gitid(f.read_bytes())
    b=sorted([r for r in a if r['file'].endswith('.bdf')],key=ids)
    assert list(map(ids,b))==[(p,s,r)for p in range(1,15)for s in range(2)for r in range(3)]
    assert all(q['identity'].startswith('sha256:')for q in b)
    return b


def get(j,row):
    for attempt in range(22):
        try:
            u=retrieve((STAGE,row))
            if 'sha256:'+u['sha256']!=row['identity']:raise ValueError('sha')
            return STAGE/ID/row['file']
        except (IOError,requests.RequestException)as e:
            if attempt in (0,3,8,16):print('waiting for source',j,attempt,type(e).__name__,flush=True)
            if attempt==21:raise RuntimeError('NEMAR temporarily unavailable')from None
            time.sleep(88)


def preview():
    r=manifest()[0]
    f=get(0,r)
    with f.open('rb')as inp:
        h=inp.read(256)
        print(h[:8],h[184:])
        n=int(h[252:]);a=inp.read(16*n)
        print(a.split())
        inp.seek(256+96*n);print(inp.read(n*8).split()[:6]);inp.seek(256+216*n);print(inp.read(n*8).split()[-5:])
    import pyedflib
    with pyedflib.EdfReader(str(f))as b:
        print('channels',b.signals_in_file,b.getSampleFrequency(0),b.getNSamples()[0],b.annotations_in_file)
        v=b.readAnnotations()
        print('events',v[0][:4],v[1][:4],v[2][:4])
    print(pd.read_csv(META/r['file'].replace('_eeg.bdf','_events.tsv'),sep='\t').head(3))

def format24(f):
    with open(f,'rb')as z:
        h=z.read(256)
        assert h[:8]==b'\xffBIOSEMI'and h[192:197]==b'BDF+C'and float(h[244:252])==1
        C=int(h[252:]);n=int(h[236:244]);size=int(h[184:192])
        def col(k,F=str):
            return np.asarray([F(z.read(k).decode('ascii').strip())for _ in range(C)])
        names=col(16);col(80);units=col(8)
        low=col(8,float);high=col(8,float);a=col(8,int);b=col(8,int)
        col(80);length=col(8,int);col(32)
        assert z.tell()==size==256*(C+1)and C==63
        assert (length[:62]==1000).all()and names[62]=='BDF Annotations'
        assert (units[:62]=='uV').all()and (high>low).all()and (b>a).all()
        scale=(high-low)/(b-a);base=low-scale*a
    if f.stat().st_size!=size+3*n*length.sum():raise ValueError('BDF shape')
    mm=np.memmap(f,mode='r',dtype='u1',offset=size,shape=(n,length.sum(),3))
    return mm,names[:62],scale[:62],base[:62]


def decode(x):
    a=x[...,0].astype(np.int32)
    a+=x[...,1].astype(np.int32)<<8
    a+=x[...,2].view('i1').astype(np.int32)<<16
    return a


def features(z):
    """Baseline subtraction on unrounded digital averages, then common average."""
    a=z['sums'].astype(float)
    b=(a[:,1:]/50.-a[:,:1]/200.)*z['scale'][None,None,:]
    return (b-b.mean(2,keepdims=True)).reshape(len(a),-1)


def fetch_record(job):
    import pyedflib
    j,r=job
    out=STORE/f'{j:03d}.npz';desc=STORE/f'{j:03d}.json'
    if out.is_file()and desc.is_file():
        meta=json.loads(desc.read_text())
        assert hashlib.sha256(out.read_bytes()).hexdigest()==meta['export']
        return meta
    f=get(j,r)
    raw,names,scale,base=format24(f)
    p,s,run=ids(r)
    name=META/r['file']
    def other(s):return name.with_name(name.name.replace('_eeg.bdf',s))
    events=pd.read_csv(other('_events.tsv'),sep='\t')
    channels=pd.read_csv(other('_channels.tsv'),sep='\t')
    cfg=json.loads(other('_eeg.json').read_text())
    np.testing.assert_array_equal(names,channels.name)
    assert cfg['SamplingFrequency']==1000 and cfg['EEGChannelCount']==62
    assert np.all(channels.sampling_frequency==1000)
    t=events['sample'].to_numpy()
    y=events.trial_type.to_numpy()=='Target'
    np.testing.assert_array_equal(y.astype(int)+1,events.value)
    np.testing.assert_allclose(events.onset,t/1000,rtol=0,atol=1.e-8)
    assert len(t)==1400 and (np.diff(t)>0).all()and (y.reshape(14,100).sum(1)==4).all()
    assert t[0]>=200 and t[-1]+1000<=len(raw)*1000
    pos=np.array([-200]+list(range(0,601,50)))
    ticks=t[:,None]+pos[None,:]
    phase=np.empty((len(t),13,62),np.int32)
    z,=np.flatnonzero(names=='Pz')
    with pyedflib.EdfReader(str(f))as lib:
        assert lib.signals_in_file==62 and (lib.getNSamples()==len(raw)*1000).all()
        np.testing.assert_array_equal(lib.getSignalLabels(),names)
        a,b,c=lib.readAnnotations()
        take=np.isin(c,['Target','NonTarget'])
        np.testing.assert_array_equal(c[take],events.trial_type.to_numpy())
        np.testing.assert_allclose(a[take]*1000,t,rtol=0,atol=1.e-5)
        assert np.all(c[~take]=='BAD_ACQ_SKIP')
        for start,d in zip(a[~take],b[~take]):
            assert not np.any((t-200<(start+d)*1000)&(t+1000>start*1000))
        cnt=0
        for i in range(62):
            v=decode(raw[:,1000*i:1000*(i+1)]).reshape(-1)
            np.testing.assert_array_equal(v,lib.readSignal(i,digital=True))
            cnt+=len(v)
            if i==z:
                pz=v
                np.testing.assert_allclose(v*scale[i]+base[i],lib.readSignal(i),atol=2.e-8,rtol=5.e-13)
            q=np.empty(len(v)+1,'i8');q[0]=0
            np.cumsum(v,dtype=np.int64,out=q[1:])
            phase[:,:,i]=np.diff(q[ticks],axis=1)
    save(out,pz=pz,scale=scale,base=base,sums=phase,tick=t,y=y,names=names)
    with np.load(out)as d:
        assert np.isfinite(features(d)).all()
        np.testing.assert_array_equal(d['pz'],pz)
        np.testing.assert_array_equal(d['sums'],phase)
    h=dict(ref=r['url'],file=j,person=p,dyad=(p+1)//2,session=s,run=run,bytes=r['bytes'],
           sha256=r['identity'].split(':')[1],events=len(t),targets=y.sum().item(),exact_digital=cnt,
           n_samp=len(raw)*1000,annotations=len(a),per_run_labels=hashlib.sha256(y.tobytes()).hexdigest(),
           pzdigest=hashlib.sha256(pz.tobytes()).hexdigest(),export=hashlib.sha256(out.read_bytes()).hexdigest())
    desc.write_text(json.dumps(h,sort_keys=True))
    del raw
    f.unlink()
    return h


def verify():
    h=digest(list(STORE.glob('*.npz')))
    assert h==pd.read_csv(ROOT/'results/S533/seal.csv').iloc[0].to_dict()
    return pd.read_csv(STORE/'manifest.csv')


def run():
    STORE.mkdir(exist_ok=True)
    rows0=[]
    with ThreadPoolExecutor(2)as pool:
        for j,r in enumerate(pool.map(fetch_record,enumerate(manifest())),1):
            rows0.append(r)
            if j%8==0 or j==1:print('BDF verified',j,flush=True)
    d=pd.DataFrame(rows0)
    d.to_csv(STORE/'manifest.csv',index=False)
    labels=[];times=[]
    for i in d.file:
        with np.load(STORE/f'{i:03d}.npz')as z:
            labels.append(z['y']);times.append(z['tick'])
    y=np.stack(labels);t=np.stack(times)
    dyad=y.reshape(7,2,6,1400)
    assert (dyad[:,0]==dyad[:,1]).all()
    block=y.reshape(-1,100);v=t.reshape(-1,14,100)
    tab(533,'integrity',[dict(files=len(d),people=d.person.nunique(),dyads=d.dyad.nunique(),
             unique_bdf=d.sha256.nunique(),unique_pz=d.pzdigest.nunique(),bytes=d.bytes.sum(),
             events=d.events.sum(),targets=d.targets.sum(),exact_values=d.exact_digital.sum(),
             channels=62,rate=1000,padding_markers=d.annotations.sum()-d.events.sum(),
             distinct_runs=d.per_run_labels.nunique(),distinct_streams=len(np.unique(block,axis=0)),
             distinct_onsets=len(np.unique(t,axis=0)),paired_matching_runs=42,
             min_interval=np.diff(v,axis=2).min(),max_interval=np.diff(v,axis=2).max(),
             min_break=(v[:,1:,0]-v[:,:-1,-1]).min(),min_target_steps=min(np.diff(np.flatnonzero(z)).min()for z in block))])
    m=digest(list(STORE.glob('*.npz')))
    tab(533,'seal',[m]);print(m)


if __name__=='__main__':run()
