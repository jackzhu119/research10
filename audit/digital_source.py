"""S675. Native 2 s quiet epochs, without rescaling and joining older covariances."""
from concurrent.futures import ThreadPoolExecutor
import sys,os,json,time,requests
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import helmert
from scipy.io import loadmat
from session_long import (L,BASE,ROOT,MI,MOTOR,GRAZ,TS,CHECK,PROJ,episodes,signals,moment,segment,
                         physical,aggregate,save,tab,sha,info,retrieve)
from shu_chronology import order
from shu_predict import key
from constant_source import PHYS,measured,target,signal
from power_lock import inspect,load

PANEL=['OpenBMI','WBCIC_2C','Graz2a','WBCIC_3C']
EXTRA=BASE/'s675extra'
REST=BASE/'s675quiet'
TMP=BASE/'s675buffer'


def roster(g):
    if g!='WBCIC_3C':return episodes(g)
    pairs=[]
    for i in range(2,12):
        v=order(3,i)
        assert v['chronological']and v['dates']>=2 and any(r[-1]for r in v['forward'])
        pairs.append(tuple(key(3,i,d+1)for d in [v['order'][0],v['order'][-1]]))
    return pairs


def subject(k):
    if not k.startswith('C3-'):return load(k)
    with np.load(EXTRA/(k+'.npz'))as f:
        assert f['sites'].tolist()==MOTOR and f['timing'].tolist()==[500,2500]
        return {t:f[t]for t in ['quiet','x','direct']}


def capture(k,raw,hz,fingerprint):
    assert raw.ndim==2 and raw.shape[0]==7 and raw.shape[1]>=hz*21
    data=raw[:,:hz*21]
    x,fs=signals(data,hz)
    short=moment(x[:,fs:].reshape(7,20,fs).transpose(1,0,2))
    two=moment(x[:,fs:].reshape(7,10,2*fs).transpose(1,0,2))
    q=subject(k)['quiet']
    np.testing.assert_allclose(short,q,rtol=0,atol=2.e-10)
    # Independently calculate covariances and apply the spatial contrast.
    # Check all direct six-site 1 s exposures for the alignment comparator.
    h=helmert(7)
    other=[]
    for j in range(10):
        a=h@np.cov(x[:,(1+2*j)*fs:(3+2*j)*fs])@h.T
        other.append(a/np.trace(a))
    np.testing.assert_allclose(two,other,rtol=0,atol=2.e-10)
    direct=[]
    for j in range(7):
        b,_=signals(np.delete(data,j,axis=0),hz)
        direct.append(moment(b[:,fs:].reshape(6,20,fs).transpose(1,0,2)))
    ref=np.stack([measured(q,p)for p in PROJ])
    np.testing.assert_allclose(direct,ref,rtol=0,atol=2.e-10)
    err=np.array([np.max(abs(short-q)),np.max(abs(two-other)),np.max(abs(direct-ref))])
    save(REST/(k+'.npz'),native=two,direct=direct,source=fingerprint,sites=MOTOR,errors=err)
    return float(np.max(err))


def lee_path(k,p):
    row,expected=info(k)
    assert not p.is_symlink()and p.stat().st_size==row['bytes']and sha(p)==expected
    a=loadmat(p,simplify_cells=True,variable_names=['EEG_MI_test'])['EEG_MI_test']
    idx=[[s.upper()for s in a['chan']].index(t)for t in MOTOR]
    r=a['pre_rest'][:,idx].T
    meta=json.loads((CHECK/(k+'.json')).read_text())
    assert a['fs']==1000 and r.shape==(7,60000)
    np.testing.assert_array_equal(a['x'][meta['pre_start']:meta['pre_end'],idx].T,r)
    assert meta['pre_end']<=meta['first']-2000
    del a
    return capture(k,r,1000,expected)


def direct(k):
    row,h=info(k)
    p=BASE/'s573raw'/MI/row['file']
    err=lee_path(k,p)
    q=TMP/MI/row['file']
    frag=q.with_name('part-'+q.name)
    if frag.exists():
        assert not frag.is_symlink()and frag.resolve().is_relative_to(TMP.resolve())
        with p.open('rb')as f,frag.open('rb')as partial:
            while data:=partial.read(1048576):
                if data!=f.read(len(data)):raise IOError('Prefix mismatch')
        frag.unlink()
    return err


def source(k):
    if (REST/(k+'.npz')).exists():return
    if sum(p.stat().st_size for p in TMP.glob('**/part-*.mat'))>2_500_000_000:
        raise IOError('Restore pending sources from archive to free scratch space')
    row,expected=info(k)
    path=TMP/MI/row['file']
    for j in range(3):
        try:
            a=retrieve((TMP,row))
            assert a['sha256']==expected
            break
        except requests.RequestException as e:
            print(k,'retry',j+1,type(e).__name__,getattr(e.response,'status_code',None),flush=True)
            if j==2:
                print(k,'restore from Drive',flush=True)
                return
            time.sleep((j+1)*35)
    result=lee_path(k,path)
    assert not path.is_symlink()and path.resolve().is_relative_to(TMP.resolve())and sha(path)==expected
    path.unlink()
    print(k,'verified',result,flush=True)


def shu(k,later=True):
    path=BASE/'s633raw'/(k+'.npz')
    meta=json.loads((TS/'meta'/(k+'.json')).read_text())
    assert sha(path)==meta['digital']
    with np.load(path)as f:
        assert f['sites'].tolist()==MOTOR and f['source_sha'].item()==meta['bdf']
        assert f['relative'].tolist()==[-2000,2500]
        r=physical(f['rest'][:1],f['scale'],f['zero'])[0]
        if k.startswith('C3-'):
            q,t=signal(k)
            a=physical(f['data'],f['scale'],f['zero'])
            early,x,direct=segment(a,1000)
            np.testing.assert_allclose(t,early,rtol=0,atol=2.e-10)
            np.testing.assert_allclose([measured(x,p)for p in PROJ],direct,rtol=0,atol=2.e-10)
            with np.load(PHYS/(k+'.npz'))as b:
                np.testing.assert_allclose(x,measured(b['raw'],helmert(7)),rtol=0,atol=2.e-10)
            z,hz=signals(r,1000)
            one=moment(z[:,hz:].reshape(7,20,hz).transpose(1,0,2))
            np.testing.assert_allclose(one,q,rtol=0,atol=2.e-10)
            save(EXTRA/(k+'.npz'),quiet=q,x=x,direct=direct,sites=MOTOR,timing=[500,2500],source=meta['digital'])
    if later:return capture(k,r,1000,meta['digital'])


def batch2(lo,hi):
    keys=[k for _,k in roster('WBCIC_2C')if lo<=int(k.split('-')[1])<=hi]
    result=[shu(k)for k in keys]
    assert len(keys)==hi-max(2,lo)+1
    print(len(result),max(result))


def batch3():
    for a,b in roster('WBCIC_3C'):
        shu(a,False);print(b,shu(b))


def public_graz(k):
    name='A'+k.split('-')[1]+'E.mat'
    row=pd.read_csv(ROOT/'catalog/graz_originals.csv').set_index('file').loc[name]
    p=TMP/'external'/name
    src=dict(dataset='external',file=name,bytes=int(row.bytes),identity='sha256:'+row.sha256,url=row.url)
    assert retrieve((TMP,src))['sha256']==row.sha256
    v=graz(k,TMP)
    assert not p.is_symlink()and p.resolve().is_relative_to(TMP.resolve())and sha(p)==row.sha256
    p.unlink()
    return v


def graz(k,folder=BASE):
    path=folder/'external'/('A'+k.split('-')[1]+'E.mat')
    h=json.loads((CHECK/(k+'.json')).read_text())['legacy_sha']
    assert not path.is_symlink()and sha(path)==h
    raw=loadmat(path,simplify_cells=True)['data'][0]
    assert raw['fs']==250
    return capture(k,raw['X'][:,[GRAZ.index(t)for t in MOTOR]].T,250,h)


def files(g):
    a=[REST/(k+'.npz')for _,k in roster(g)]
    if g=='WBCIC_3C':a +=[EXTRA/(k+'.npz')for v in roster(g)for k in v]
    return a


def seal():
    rows=[]
    for g in PANEL:
        if g!='WBCIC_3C':inspect(g,664)
        keys=[k for _,k in roster(g)]
        count=0;errors=[]
        for k in keys:
            with np.load(REST/(k+'.npz'))as a:
                assert a['native'].shape==(10,6,6)and a['direct'].shape==(7,20,5,5)
                assert a['sites'].tolist()==MOTOR
                errors.append(a['errors'])
            count+=len(subject(k)['x'])
        e=np.max(errors,axis=0)
        rows.append(dict(panel=g,n=len(keys),quiet_windows=10*len(keys),events=count,
                     one=e[0],two=e[1],six=e[2],**aggregate(files(g))))
    tab(675,'input',rows)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='source':
        # Two files at once. Retire complete copies only after identity checks.
        keys=[k for _,k in roster('OpenBMI')if int(sys.argv[2])<=int(k.split('-')[1])<=int(sys.argv[3])]
        with ThreadPoolExecutor(int(sys.argv[4]))as ex:list(ex.map(source,keys))
    elif mode=='drive':print(direct(sys.argv[2]))
    elif mode=='w2':batch2(int(sys.argv[2]),int(sys.argv[3]))
    elif mode=='w3':batch3()
    elif mode=='graz':
        for a,k in roster('Graz2a'):print(k,graz(k))
    elif mode=='public':
        for _,k in roster('Graz2a'):
            if not (REST/(k+'.npz')).exists():print(k,public_graz(k),flush=True)
    elif mode=='seal':seal()
    else:raise ValueError()
