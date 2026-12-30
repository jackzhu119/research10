"""S664: single fixed longer epoch, cross-checked with earlier retained arrays.

All signals, projections and labels are private. The optional archive receipts
check byte identity with a previous capture without needing a second persistent
copy. Only -this script's own- verified NEMAR cache beneath s664stream is retired.
"""
import sys,json,os
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.linalg import helmert
from scipy.io import loadmat
from impact_inputs import (BASE,ROOT,CHECK,TS,FULL,MOTOR,subset,measured,sha,
                           signal,target,roster,save,tab,aggregate)
from rest_sources import manifest,retrieve,MI,signals
from shu_extract import physical
from multisite_source import GRAZ

L=BASE/'s664long'
TMP=BASE/'s664stream'
PHYSICAL=[np.flatnonzero(np.arange(7)!=i)for i in range(7)]
PROJ=np.stack([subset(MOTOR,[MOTOR[j]for j in ids])for ids in PHYSICAL])
PANELS=('OpenBMI','WBCIC_2C','Graz2a')


def episodes(panel):
    b=[(r[0],r[-1])for r,ok in roster(panel)if any(ok)]
    if len(b)!=dict(OpenBMI=53,WBCIC_2C=50,Graz2a=8)[panel]:raise ValueError('Bad roster')
    return b


def moment(x):
    z=helmert(x.shape[-2])@(x-x.mean(-1,keepdims=True))
    s=z@z.swapaxes(-2,-1)
    tr=s.trace(axis1=-2,axis2=-1)
    if not np.isfinite(s).all() or np.min(tr)<=0:raise ValueError('Nonfinite or empty signal')
    return s/tr[...,None,None]


def recorded(raw,hz,at=None):
    """Filter only the supplied physical channels. No imputed inputs."""
    x,fs=signals(raw,hz)
    if at is None:
        assert raw.shape[-1]==4500 and hz==1000
        q=x[...,2*fs:]
    else:
        assert fs==hz==250
        q=x[:,at[:,None]+np.arange(5*fs//2)].transpose(1,0,2)
    assert q.ndim==3 and q.shape[2]*2==fs*5
    return moment(q[...,:fs]),moment(q[...,fs//2:])


def segment(raw,hz,at=None):
    x,z=recorded(raw,hz,at)
    # Remove the channel before filtering. Never read task values from it.
    six=np.stack([recorded(raw[...,idx,:],hz,at)[1]for idx in PHYSICAL])
    return x,z,six


def package(key,pre,hz,pieces,labels,fingerprint,source_bytes):
    q,t=signal(key)
    np.testing.assert_array_equal(target(key),labels)
    u,fs=signals(pre[...,:21*hz],hz)
    rest=moment(u[:,fs:].reshape(7,20,fs).transpose(1,0,2))
    old,x,direct=[np.concatenate(v,axis=int(j==2)) for j,v in enumerate(zip(*pieces))]
    alt=np.stack([measured(x,P) for P in PROJ])
    errors=[]
    for a,b in [(rest,q),(old,t),(direct,alt)]:
        np.testing.assert_allclose(a,b,rtol=0,atol=2.e-10)
        errors.append(np.max(np.abs(a-b)))
    assert len(labels)==len(x)and x.shape[1:]==(6,6)and direct.shape==(7,len(x),5,5)
    # Per-trial sample scatter may be rank deficient (e.g. exact flat
    # traces). It is never inverted. Validate PSD as in personal_quiet,
    # while requiring the actual quiet reference and mean scatter to be PD.
    for a in (x,rest):
        assert np.min(np.linalg.eigvalsh(a))>=-1.e-8
        assert np.min(np.linalg.eigvalsh(a.mean(0)))>0
    save(L/(key+'.npz'),quiet=rest,x=x,direct=direct,errors=errors,source=fingerprint,
         source_bytes=source_bytes,timing=[500,2500],sites=MOTOR)
    return key,len(x),max(errors)


def check_receipt(code,path,size,digest):
    if 'R10_RECEIPTS'not in os.environ:return
    p=Path(os.environ['R10_RECEIPTS'])/code
    r=json.loads(p.with_suffix('.json').read_text())
    receipt=json.loads(p.with_suffix('.reassembled').read_text())
    assert receipt['mode']in {'verifyall','full'} and receipt['bytes']==r['bytes']
    assert receipt['verified_volumes']==len(r['groups']) and receipt['originals']==r['files']
    v=[t for g in r['groups']for t in g if t['source']==path]
    assert len(v)>0 and sum(t['length']for t in v)==size
    assert all(t['sha256']==digest and t['bytes']==size for t in v)


def info(key):
    _,p,v,_=key.split('-')
    file=f'sourcedata/session{v}/s{int(p)}/sess{int(v):02d}_subj{p}_EEG_MI.mat'
    row=manifest()[file]
    expected=row['identity'].split(':')[1]
    assert expected==json.loads((CHECK/(key+'.json')).read_text())['sha']
    check_receipt(f'Matrix29-MI-573-{v}-{p}',f's573raw/{MI}/{file}',row['bytes'],expected)
    return row,expected


def lee(key,also=None):
    row,expected=info(key)
    f=TMP/MI/row['file']
    m=retrieve((TMP,row))
    assert m['sha256']==expected
    z=loadmat(f,variable_names=['EEG_MI_test'],simplify_cells=True)['EEG_MI_test']
    assert z['fs']==1000 and z['class'].tolist()==[['1','right'],['2','left']]
    keep=[[s.upper()for s in z['chan']].index(i)for i in MOTOR]
    ids=z['t'].astype(int)
    labels=(z['y_dec']==1).astype(int)
    np.testing.assert_array_equal(z['y_class']=='right',labels)
    np.testing.assert_array_equal(z['y_logic'][0],labels)
    np.testing.assert_array_equal(z['ival'],np.arange(1,4001))
    assert len(ids)==100 and np.all(np.diff(ids)>4500)and np.min(ids)>=2000
    pre=z['pre_rest'][:,keep].T
    assert pre.shape==(7,60000)
    x=np.ascontiguousarray(z['x'][:,keep].T)
    ref=json.loads((CHECK/(key+'.json')).read_text())
    np.testing.assert_array_equal(x[:,ref['pre_start']:ref['pre_end']],pre)
    assert ref['pre_end']<=ids[0]-2000 and ids[0]==ref['first'] and ids[-1]==ref['last']
    for j,col in enumerate(keep):
        np.testing.assert_array_equal(x[j,ids[:,None]+np.arange(4000)],z['smt'][:,:,col].T)
    trials=x[:,ids[:,None]+np.arange(-2000,2500)].transpose(1,0,2)
    del z,x
    a=package(key,pre,1000,[segment(trials,1000)],labels,expected,row['bytes'])
    if also is not None:also(key,trials)
    if not f.is_symlink()and f.resolve().is_relative_to(TMP.resolve())and sha(f)==expected:
        f.unlink()
    else:raise ValueError('Cache changed')
    return a


def shu(key):
    meta=json.loads((TS/'meta'/(key+'.json')).read_text())
    f=BASE/'s633raw'/(key+'.npz')
    fingerprint=sha(f)
    assert fingerprint==meta['digital']
    with np.load(f)as z:
        assert z['sites'].tolist()==MOTOR and z['source_sha'].item()==meta['bdf']
        assert z['relative'].tolist()==[-2000,2500]
        pre=physical(z['rest'][:1],z['scale'],z['zero'])[0]
        trials=physical(z['data'],z['scale'],z['zero'])
        with np.load(TS/'truth'/(key+'.npz'))as b:
            np.testing.assert_array_equal(z['tick'],b['tick'])
            np.testing.assert_array_equal(z['anchor'],b['anchors'])
            y=b['hand']
    return package(key,pre,1000,[segment(trials,1000)],y,fingerprint,f.stat().st_size)


def graz(key):
    _,i,v=key.split('-')
    f=BASE/'external'/('A'+i+'TE'[int(v)-1]+'.mat')
    expected=json.loads((CHECK/(key+'.json')).read_text())['legacy_sha']
    assert sha(f)==expected
    check_receipt('Graz-Originals','external/'+f.name,f.stat().st_size,expected)
    raw=loadmat(f,simplify_cells=True)['data']
    keep=[GRAZ.index(t)for t in MOTOR]
    assert len(raw)==9 and max(keep)<22
    pre=raw[0]['X'][:,keep].T
    pieces=[];labels=[]
    for r in raw[-6:]:
        assert r['fs']==250 and list(r['classes'])[:2]==['left hand','right hand']
        t=r['trial'].astype(int)-1
        y=r['y'].astype(int)
        assert len(y)==len(t)==48 and (np.diff(t)>=1500).all()
        active=t[y<=2]+500
        pieces.append(segment(r['X'][:,keep].T,250,active))
        labels.extend(y[y<=2]-1)
    return package(key,pre,250,pieces,labels,expected,f.stat().st_size)


def freeze():
    out=[]
    for panel in PANELS:
        keys=[k for v in episodes(panel)for k in v]
        paths=[L/(k+'.npz')for k in keys]
        records=[];errors=[];total=0
        for p in paths:
            with np.load(p)as a:
                records.append(len(a['x']))
                assert a['timing'].tolist()==[500,2500]
                errors.append(a['errors'])
                total+=int(a['source_bytes'])
        row=dict(panel=panel,people=len(paths)//2,events=sum(records),six_views=sum(records)*7,
             bytes_read=total,quiet=max(x[0]for x in errors),early=max(x[1]for x in errors),
             six=max(x[2]for x in errors),**aggregate(paths))
        out.append(row)
    tab(664,'seal',out)


def batch(panel,workers,start=0,stop=None):
    f={'OpenBMI':lee,'WBCIC_2C':shu,'Graz2a':graz}[panel]
    keys=[j for v in episodes(panel)for j in v][start:stop]
    missing=[k for k in keys if not (L/(k+'.npz')).exists()]
    if panel=='OpenBMI':
        for k in keys:info(k)
    with ProcessPoolExecutor(workers)as pool:
        for x in pool.map(f,missing):print(*x,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':freeze()
    elif sys.argv[1]=='pilot':
        print(shu('C2-001-1'),flush=True)
        print(lee('lee-01-1-test'),flush=True)
    elif sys.argv[1]=='check':
        s=[info(k)[0]['bytes']for p in episodes('OpenBMI')for k in p]
        print(len(s),sum(s))
    else:batch(sys.argv[1],*map(int,sys.argv[2:]))
