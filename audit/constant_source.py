"""S668. Recover the physical reference required for a constant-trace control.

Contrasts alone cannot simulate a flat electrode on the acquisition reference.
This pass explicitly retains seven-site physical covariance and compares its
projection with S664. Never assume the lost electrode equals the observed mean.
"""
from pathlib import Path
import hashlib,os,sys,time
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy.io import loadmat
from scipy.linalg import helmert
from session_long import (TMP,MI,info,episodes,physical,GRAZ,ROOT,L,BASE,TS,signals,sha,signal as previous_signal,
                   target as previous_target,save,tab,aggregate,MOTOR,retrieve,measured,check_receipt)
from rest_mdm import normalize
from shu_extract import RAW
import json
from known_loss import physical_views

PHYS=BASE/'s668physical'
TEMP=BASE/'s668stream'
PANELS=('OpenBMI','WBCIC_3C','Graz2a')
FAULTS=((2,),(2,3))


def archive(k,kind):
    p=TS/kind/(k+'.npz')
    meta=json.loads((TS/'meta'/(k+'.json')).read_text())
    assert meta['key']==k and sha(p)==meta[kind]
    with np.load(p)as a:return dict(a)


def signal(k):
    if not k.startswith('C3-'):return previous_signal(k)
    a=archive(k,'signal')
    return a['first'],a['task']


def target(k):
    if not k.startswith('C3-'):return previous_target(k)
    y=archive(k,'truth')['hand'].astype(int)
    assert set(y)=={0,1}
    return y


def roster(panel):
    if panel=='WBCIC_3C':return [[f'C3-{i:03d}-{v}'for v in (1,2,3)]for i in range(2,12)]
    return episodes(panel)


def trials(panel):
    return [k for keys in roster(panel)for k in keys]


def raw_cov(x):
    x=x-x.mean(2,keepdims=True)
    return normalize(x@x.transpose(0,2,1))


def put(k,q):
    # Independently cross-check physical and contrast calculations.
    prior,y=signal(k)
    pre,plain,bad,first,second,fixed=[np.concatenate(r)for r in zip(*q)]
    actual=(first,second)
    np.testing.assert_allclose(measured(pre,helmert(7)),y,atol=2.e-10,rtol=0)
    assert set(target(k))=={0,1} and len(plain)==len(target(k))
    err=[]
    for j,z in enumerate(FAULTS):
        v,flat=physical_views(plain,z)
        e=np.max(abs(actual[j]-v))
        h=np.max(abs(fixed[:,j]-flat))
        assert max(e,h)<2.e-9
        err.append([e,h])
    save(PHYS/(k+'.npz'),raw=plain,old=pre,zero=bad,errors=err,sites=MOTOR)
    return k,len(plain),float(np.max(err)),int(bad.any(1).sum())


def block(raw,hz,at=None):
    x,fs=signals(raw,hz)
    if at is None:
        assert hz==1000 and fs==200 and raw.shape[1:]==(7,4500)
        early=x[...,2*fs:3*fs];late=x[...,5*fs//2:]
        eq=np.ptp(raw[...,2500:],axis=2)==0
    else:
        assert hz==250 and fs==250 and raw.shape[0]==7
        early=x[:,at[:,None]+np.arange(250)].transpose(1,0,2)
        span=at[:,None]+np.arange(125,625)
        late=x[:,span].transpose(1,0,2)
        eq=(np.ptp(raw[:,span],axis=-1).T==0)
    assert early.shape[-1]==fs and late.shape[-1]==2*fs
    held=[];lost=[]
    for z in FAULTS:
        # Remove the missing sites before calculating contrasts.
        good=np.delete(late,z,axis=1)
        h=helmert(good.shape[1])
        held.append(raw_cov(h@good))
        flat=late.copy()
        flat[:,z,:]=0
        lost.append(raw_cov(helmert(7)@flat))
    return raw_cov(early),raw_cov(late),eq,*held,np.stack(lost,axis=1)


def from_mat(k,fp,expected):
    # Read position independent of the lifetime of a concurrent S664 cache file.
    h=hashlib.sha256()
    while b:=fp.read(1048576):h.update(b)
    assert h.hexdigest()==expected
    fp.seek(0)
    z=loadmat(fp,variable_names=['EEG_MI_test'],simplify_cells=True)['EEG_MI_test']
    ids=np.asarray(z['t'],int)
    assert len(ids)==100 and z['fs']==1000
    q=[list(map(str.upper,z['chan'])).index(n)for n in MOTOR]
    np.testing.assert_array_equal(target(k),z['y_dec']==1)
    t=z['x'][:,q].T[:,ids[:,None]+np.arange(-2000,2500)].transpose(1,0,2)
    np.testing.assert_array_equal(t[:,:,2000:],z['smt'][:2500,:,q].transpose(1,2,0))
    del z
    return put(k,[block(t,1000)])


def example(k):
    if k.startswith('lee-'):
        row,expected=info(k)
        p=TEMP/MI/row['file']
        r=retrieve((TEMP,row))
        assert r['sha256']==expected
        with p.open('rb')as fp:a=from_mat(k,fp,expected)
    elif k.startswith('graz-'):
        _,i,v=k.split('-')
        name='A'+i+'TE'[int(v)-1]+'.mat'
        r=pd.read_csv(ROOT/'catalog/graz_originals.csv').set_index('file').loc[name]
        expected=r.sha256
        check_receipt('Graz-Originals','external/'+name,r.bytes,expected)
        p=TEMP/'external'/name
        row=dict(dataset='external',file=name,bytes=int(r.bytes),url=r.url,identity='sha256:'+expected)
        assert retrieve((TEMP,row))['sha256']==expected
        raw=loadmat(p,simplify_cells=True)['data']
        keep=[GRAZ.index(t)for t in MOTOR]
        parts=[]
        for b in raw[-6:]:
            start=(b['trial']-1+500)[b['y']<=2].astype(int)
            parts.append(block(b['X'][:,keep].T,250,start))
        a=put(k,parts)
    else:
        p=RAW/(k+'.npz')
        t=json.loads((TS/'meta'/(k+'.json')).read_text())
        assert sha(p)==t['digital']
        with np.load(p)as r:
            assert r['sites'].tolist()==MOTOR and r['relative'].tolist()==[-2000,2500]
            v=physical(r['data'],r['scale'],r['zero'])
        return put(k,[block(v,1000)])
    if not p.is_symlink()and p.resolve().is_relative_to(TEMP.resolve())and sha(p)==expected:
        p.unlink()
    else:raise ValueError('Source changed')
    return a


def reuse():
    """Consume the remaining finite S664 batch in RAM if it is still in progress.
    Reading an already-open file does not hold up or modify the source pass.
    Can always be replaced by example(k) with a verified archive readback.
    """
    keys=trials('OpenBMI')
    lookup={TMP/MI/info(k)[0]['file']:k for k in keys}
    pending=[];active=set()
    with ThreadPoolExecutor(1)as ex:
        def one(fp,k,expected):
            with fp:return from_mat(k,fp,expected)
        last=time.monotonic()
        while len(list(L.glob('lee-*-test.npz')))<len(keys)+1 and time.monotonic()-last<600:
            for p in TMP.glob('**/sess*_EEG_MI.mat'):
                k=lookup.get(p)
                if k is None or k in active or (PHYS/(k+'.npz')).exists():continue
                row,expected=info(k)
                try:fp=p.open('rb')
                except FileNotFoundError:continue
                pending.append(ex.submit(one,fp,k,expected));active.add(k)
                last=time.monotonic()
            for f in pending[:]:
                if f.done():
                    print(*f.result(),flush=True);pending.remove(f)
            time.sleep(1)
        for f in pending:print(*f.result(),flush=True)


def seal():
    rows=[]
    for panel in PANELS:
        files=[];v=[];eligible=[];bad=[];difference=0.;n=0;held=0
        for person in roster(panel):
            minus=False;total=0
            for k in person:
                p=PHYS/(k+'.npz')
                files.append(p)
                with np.load(p)as b:
                    assert b['sites'].tolist()==MOTOR
                    x=b['raw'];err=b['errors'];eq=b['zero']
                v.append(err.max())
                n+=len(x)
                bad.append(int(eq.any(1).sum()))
                minus=minus or eq.any()
                assert len(x)>40
                total+=len(x)-40
                if panel!='WBCIC_3C':
                    with np.load(L/(k+'.npz'))as a:
                        difference=max(difference,float(abs(a['x']-measured(x,helmert(7))).max()))
            eligible.append(int(not minus))
            if not minus:held+=total
        assert difference<2.e-9
        rows.append(dict(panel=panel,people=len(eligible),analyzable=sum(eligible),sessions=len(files),
            time_windows=n,flat=sum(bad),queries=held,projection=max(v),S664_error=difference if panel!='WBCIC_3C'else np.nan,
            **aggregate(files)))
    tab(668,'seal',rows)


if __name__=='__main__':
    if sys.argv[1]=='reuse':reuse()
    elif sys.argv[1]=='seal':seal()
    else:
        panel=sys.argv[1]
        keys=trials(panel)[int(sys.argv[3])if len(sys.argv)>3 else 0:int(sys.argv[4])if len(sys.argv)>4 else None]
        missing=[k for k in keys if not (PHYS/(k+'.npz')).exists()]
        with ProcessPoolExecutor(int(sys.argv[2]))as pool:
            for row in pool.map(example,missing):print(*row,flush=True)
