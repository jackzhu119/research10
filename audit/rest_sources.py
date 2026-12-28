"""S573. True acquisition rest, preparation and task separated before feature extraction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO
from functools import lru_cache
from hashlib import sha256
import csv, json, sys, re, time
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.io import loadmat
from scipy.signal import butter, sosfilt, sosfilt_zi
from first_order import ROOT, BASE, tab
from physio_clock import edf
from physionet_source import obtain
from external_sources import retrieve
from nemar_screen import fetch, HOST

CHANNELS='FC3 FC1 FC2 FC4 C3 C1 CZ C2 C4 CP3 CP1 CPZ CP2 CP4'.split()
SEVEN='FC1 FC2 C3 CZ C4 CP1 CP2'.split()
Q=helmert(14)
ORIG=BASE/'previous'
VIEWS=BASE/'s573data'
RAW=BASE/'s573raw'
CHECK=BASE/'s573audit'
MI='nm000338'
MAN='6a5b6df6c28f241f74a84013f2e28a004f0c3567da4f69e41a6b9800febc2637'


def digest(f):
    import hashlib
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()


@lru_cache(None)
def legacy(k):
    name=f'R10-{k:04d}'
    with (ROOT/'catalog/files.csv').open() as f:
        row=next(r for r in csv.DictReader(f) if r['key']==name)
    path=ORIG/(name+'.zip')
    if digest(path)!=row['sha256']:raise ValueError(name)
    return path


def causal(x,fs,band):
    h=butter(4,band,fs=fs,btype='bandpass',output='sos')
    z=sosfilt_zi(h).reshape((len(h),)+(1,)*(x.ndim-1)+(2,))*x[None,...,:1]
    return sosfilt(h,x,axis=-1,zi=z)[0]


def signals(x,fs):
    v=causal(np.asarray(x,float),fs,(1.,40.))
    if fs==1000:v=v[...,::5];fs=200
    return causal(v,fs,(8.,30.)),fs


def covs(x):
    z=Q@(x-x.mean(-1,keepdims=True))
    g=z@z.swapaxes(-1,-2)
    assert np.isfinite(g).all()
    t=g.trace(axis1=-1,axis2=-2)
    if np.any(t<=0):raise ValueError('No power')
    return g/t[...,None,None]


def baseline(x,fs):
    out,f=signals(x[...,:21*fs],fs)
    assert out.shape==(14,21*f)
    return covs(out[:,f:].reshape(14,20,f).transpose(1,0,2))


def store(k,stats,y,**arrays):
    hidden=VIEWS/'inputs'/(k+'.npz')
    truth=VIEWS/'labels'/(k+'.npz')
    for f,a in [(hidden,arrays),(truth,dict(y=y))]:
        f.parent.mkdir(exist_ok=True,parents=True)
        with f.with_suffix('.part').open('wb')as h:np.savez_compressed(h,**a)
        f.with_suffix('.part').replace(f)
    assert len(arrays['task'])==len(arrays['pre'])==len(y)==len(arrays['ordinal'])
    assert set(y)=={0,1}
    r=dict(key=k,events=len(y),left=int(sum(y==0)),right=int(sum(y==1)),inputs=digest(hidden),
           truth=digest(truth),**stats)
    CHECK.mkdir(exist_ok=True)
    (CHECK/(k+'.json')).write_text(json.dumps(r,sort_keys=True)+'\n')


@lru_cache(None)
def manifest():
    url=HOST+MI+'/v1.0.5/'
    raw=fetch(url+'manifest.json',BASE/'s573screen'/(MI+'-manifest.json'))
    assert sha256(raw).hexdigest()==MAN
    result={}
    for row in json.loads(raw):
        path=row['path']
        if not path.endswith('.mat'):continue
        assert row['bytes_url']==url+path and row['checksum_algorithm']=='sha256'
        result[path]=dict(dataset=MI,file=path,bytes=row['size'],url=row['bytes_url'],identity='sha256:'+row['checksum'])
    assert len(result)==108
    return result


def locate(x,b):
    j=CHANNELS.index('C3')
    candidates=np.flatnonzero(x[j]==b[j,0])
    hits=[int(i)for i in candidates if i+b.shape[1]<=x.shape[1] and
          np.array_equal(x[j,i:i+8],b[j,:8]) and np.array_equal(x[:,i:i+b.shape[1]],b)]
    if len(hits)!=1:raise ValueError(('independent rest location',len(hits)))
    return hits[0]


def phase(f,p,v,stage,old,source_sha):
    field='EEG_MI_'+stage
    z=loadmat(f,variable_names=[field],simplify_cells=True)[field]
    assert z['fs']==1000 and z['class'].tolist()==[['1','right'],['2','left']]
    y=(z['y_dec']==1).astype(np.int8)
    t=z['t'].astype(int)
    assert np.array_equal(z['y_class']=='right',y) and np.array_equal(z['y_logic'][0],y)
    assert np.array_equal(z['y_class']=='left',1-y) and np.array_equal(z['y_logic'][1],1-y)
    assert len(t)==100 and np.all(np.diff(t)>4000) and t[0]>=2000
    assert np.array_equal(z['ival'],np.arange(1,4001))
    if stage=='train':
        np.testing.assert_array_equal(old['hand'],y)
        np.testing.assert_array_equal(old['event_sample_1based'],t)
    names=[n.upper() for n in z['chan']]
    assert len(set(names))==62
    keep=[names.index(n) for n in CHANNELS]
    x=np.ascontiguousarray(z['x'][:,keep].T)
    br=np.ascontiguousarray(z['pre_rest'][:,keep].T)
    assert br.shape==(14,60000) and np.isfinite(br).all()
    a=locate(x,br)
    assert a+br.shape[-1]<=t[0]-2000
    q=t[:,None]+np.arange(4000)
    for i,j in enumerate(keep):
        assert np.array_equal(x[i,q],z['smt'][:,:,j].T)
    active=x[:,t[:,None]+np.arange(-2000,1000)].transpose(1,0,2)
    xx,fs=signals(active,1000)
    pre=covs(xx[...,fs:2*fs])
    task=covs(xx[...,2*fs:3*fs])
    k=f'lee-{p:02d}-{v}-{stage}'
    s=dict(dataset='Lee',visit=v,phase=stage,fs=1000,pre_start=a,pre_end=a+60000,first=int(t[0]),
           gap=int(t[0]-a-60000),last=int(t[-1]),samples=x.shape[-1],matched_samples=int(q.size*14),
           sha=source_sha,legacy_sha=old['source_sha256'].item())
    store(k,s,y,rest=baseline(br,1000),pre=pre,task=task,ordinal=np.arange(1,len(y)+1))
    print(k,'aligned',s['gap'],len(t),flush=True)


def lee(p,v):
    key=f'sourcedata/session{v}/s{p}/sess{v:02d}_subj{p:02d}_EEG_MI.mat'
    row=manifest()[key]
    with ZipFile(legacy(27+(p-1)//9)) as z:
        data=np.load(BytesIO(z.read(f'OpenBMI-S{p:02d}-D{v}.npz')))
    assert data['source_original_bytes']==row['bytes']
    for it in range(5):
        try:
            a=retrieve((RAW,row));break
        except OSError:
            if it==4:raise
            time.sleep(20)
    assert a['sha256']==row['identity'][7:]
    # R4 retained an extracted train-only MATLAB member for most files.
    import hashlib
    f=RAW/MI/key
    with f.open('rb')as fp:
        assert hashlib.file_digest(fp,'md5').hexdigest()==data['source_original_md5'].item()
    tag=int(data['source_train_tag_offset'])
    n=int(data['source_bytes'])
    with f.open('rb')as fp:
        sig=sha256(fp.read(128))
        if n!=row['bytes']:fp.seek(tag)
        left=n-128
        while left:
            chunk=fp.read(min(2**20,left))
            if not chunk:raise EOFError('Legacy MAT receipt')
            sig.update(chunk)
            left-=len(chunk)
        assert sig.hexdigest()==data['source_sha256'].item()
    for stage in ('train','test'):phase(f,p,v,stage,data,a['sha256'])


def stieger():
    for v,k in [(4,1965),(3,1979)]:
        with ZipFile(legacy(k)) as z:
            for p in range(1,63):
                with np.load(BytesIO(z.read(f'S{p:02d}-E{v:02d}.npz')))as d:
                    c,y=d['cov'][:,:2],d['hand']
                    assert c.shape==(len(y),2,13,13) and np.isfinite(c).all()
                    ordinal=d['lr_ordinal'] if v==4 else np.arange(1,len(y)+1)
                    assert np.all(np.diff(ordinal)>0)
                    s=dict(dataset='Stieger',visit=v,phase='LR',native=int(d['native_lr']),legacy=k)
                    store(f'stg-{p:02d}-{v}',s,y,pre=c[:,0],task=c[:,1],ordinal=ordinal)


@lru_cache(None)
def physio_sources():
    out={}
    for stage in (128,129):
        with (ROOT/f'results/S{stage}/source.csv').open()as f:
            for r in csv.DictReader(f):out[r['source']]=r['sha256']
    return out


def physio(p):
    pre=[];tasks=[];ys=[];baselines={};rates=[];boundary=0;fs0=[];obs=[]
    with TemporaryDirectory(dir=BASE)as tmp:
        for run in (1,2,4,8,12):
            name=f'S{p:03d}/S{p:03d}R{run:02d}.edf'
            path=obtain(Path(tmp),name,physio_sources()[name])
            x,names,ev,qc=edf(path)
            x=x[[names.index(q)for q in CHANNELS]]
            fs=ev.fs;rates.append(fs)
            if run<3:
                baselines['rest' if run==1 else 'closed']=baseline(x,fs)
                fs0.append(x.shape[1]/fs)
            else:
                xf,fr=signals(x,fs)
                assert fr==fs
                ix=np.flatnonzero(ev.code>0)
                y=ev.code[ix]-1
                starts=ev.start[ix]
                assert (starts>=fs).all() and (starts+fs<=x.shape[-1]).all()
                assert (ev.n[ix]>=fs).all()
                boundary+=int(np.sum((ev.code[ix-1]!=0)|(ev.start[ix-1]>starts-fs)))
                q=starts[:,None]+np.arange(fs)
                pre.append(covs(xf[:,q-fs].transpose(1,0,2)))
                tasks.append(covs(xf[:,q].transpose(1,0,2)))
                ys.append(y);obs.extend([run]*len(y))
            path.unlink()
    y=np.concatenate(ys).astype('i1')
    s=dict(dataset='PhysioNet',phase='MI',visit=1,fs='/'.join(map(str,rates)),
        eyesopen_sec=fs0[0],eyesclosed_sec=fs0[1],nonstandard_prior=boundary)
    store(f'phy-{p:03d}',s,y,task=np.concatenate(tasks),pre=np.concatenate(pre),run=obs,
          ordinal=np.arange(1,len(y)+1),**baselines)
    return len(y)


def seal():
    r=[json.loads(f.read_text())for f in sorted(CHECK.glob('*.json'))]
    for a in r:
        for name,typ in [('inputs','inputs'),('labels','truth')]:
            assert digest(VIEWS/name/(a['key']+'.npz'))==a[typ]
    tb=pd.DataFrame(r)
    assert tb.key.nunique()==len(r)
    output=[]
    for (ds,v,phase),g in tb.groupby(['dataset','visit','phase']):
        rec=dict(dataset=ds,visit=v,phase=phase,n=len(g),events=g.events.sum(),left=g.left.sum(),right=g.right.sum(),
          seal=sha256(''.join(g.inputs+g.truth).encode()).hexdigest())
        if ds=='Lee':
            rec.update(gap_min_ms=g.gap.min(),gap_max_ms=g.gap.max(),matched=int(g.matched_samples.sum()))
        if ds=='PhysioNet':rec.update(nonstandard_prior=g.nonstandard_prior.sum())
        output.append(rec)
    tab(573,'source',output)
    print(pd.DataFrame(output)[['dataset','visit','phase','n','events']].to_string(index=False))


if __name__=='__main__':
    act=sys.argv[1]
    if act=='lee':lee(*map(int,sys.argv[2:]))
    if act=='local':
        stieger()
        if len(sys.argv)==2 or sys.argv[2]=='physio':
            use=[p for p in range(1,110) if not(CHECK/f'phy-{p:03d}.json').exists()]
            with ThreadPoolExecutor(4) as ex:print('PhysioNet',len(use),sum(ex.map(physio,use)))
    if act=='seal':seal()
