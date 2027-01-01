"""S739. Middle assessment not used in fitting either personal decoder.

Temporary raw copies, if made, belong in the RAM staging area only.
Originals have already been archived. Set R10_RECEIPTS to check against
Drive recovery metadata as well as repository and extracted-file hashes.
"""
import sys,json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.linalg import helmert
from scipy.io import loadmat
from session_long import (BASE,CHECK,MI,TS,MOTOR,info,retrieve,recorded,signals,
                          moment,physical,signal,target,roster,save,sha,tab)
from typing_packets import digest

RAW=BASE/'s739raw'
INPUT=BASE/'s739inputs'
SHU='WBCIC_2C'
LEE='OpenBMI'
SHIN='Shin2017A'
GROUPS=[SHU,LEE,SHIN]


def triples(g):
    if g==SHU:
        x=[tuple(k)for k,ok in roster(g)if all(ok)]
        assert len(x)==41 and all(len(set(r))==3 for r in x)
    else:
        assert g==LEE
        x=[(v,u.removesuffix('test')+'train',u)for (v,u),ok in roster(g)if all(ok)]
        assert len(x)==53
    return x


def name(k):
    return INPUT/(k+'.npz')


def pack(k,pre,trials,labels,fingerprint,size,destination=None):
    q,t=signal(k)
    np.testing.assert_array_equal(target(k),labels)
    assert pre.ndim==2 and pre.shape[0]==7 and pre.shape[1]>=21000
    assert trials.shape==(len(labels),7,4500)
    u,hz=signals(pre[:,:21000],1000)
    assert hz==200 and u.shape==(7,4200)
    rest=moment(u[:,hz:].reshape(7,20,hz).transpose(1,0,2))
    quiet=moment(u[:,hz:].reshape(7,10,2*hz).transpose(1,0,2))
    prior,task=recorded(trials,1000)
    # Recheck each 2 s window by spatially projecting direct covariances.
    def projected(a):
        h=helmert(7)
        v=h@np.cov(a)@h.T
        return v/np.trace(v)
    alt=np.stack([projected(u[:,j*hz:(j+2)*hz])for j in range(1,21,2)])
    data,_=signals(trials,1000)
    other=np.stack([projected(x[:,5*hz//2:])for x in data])
    errors=[]
    for a,b in ((q,rest),(t,prior),(quiet,alt),(task,other)):
        np.testing.assert_allclose(a,b,rtol=0,atol=2e-10)
        errors.append(np.max(abs(a-b)))
    assert np.min(np.linalg.eigvalsh(np.concatenate([quiet,task])))>=-1e-8
    if destination is None:
        save(name(k),quiet=quiet,task=task,ref=errors,source=fingerprint,size=size,sites=MOTOR)
    else:
        save(destination,quiet=quiet,one=rest,task=task,ref=errors,source=fingerprint,size=size,sites=MOTOR)
    return k,len(task),max(errors)


def shu(k):
    meta=json.loads((TS/'meta'/(k+'.json')).read_text())
    f=BASE/'s633raw'/(k+'.npz')
    h=sha(f)
    assert h==meta['digital']
    with np.load(f)as z,np.load(TS/'truth'/(k+'.npz'))as y:
        assert z['sites'].tolist()==MOTOR and z['source_sha'].item()==meta['bdf']
        assert z['relative'].tolist()==[-2000,2500]
        np.testing.assert_array_equal(z['tick'],y['tick'])
        np.testing.assert_array_equal(z['anchor'],y['anchors'])
        pre=physical(z['rest'][:1],z['scale'],z['zero'])[0]
        trials=physical(z['data'],z['scale'],z['zero'])
        return pack(k,pre,trials,y['hand'],h,f.stat().st_size)


def phase(k,path,h,row,destination=None):
    var='EEG_MI_'+k.split('-')[-1]
    z=loadmat(path,variable_names=[var],simplify_cells=True)[var]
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
    ref=json.loads((CHECK/(k+'.json')).read_text())
    np.testing.assert_array_equal(x[:,ref['pre_start']:ref['pre_end']],pre)
    assert ref['pre_end']<=ids[0]-2000 and ids[0]==ref['first']and ids[-1]==ref['last']
    for j,c in enumerate(keep):
        np.testing.assert_array_equal(x[j,ids[:,None]+np.arange(4000)],z['smt'][:,:,c].T)
    trials=x[:,ids[:,None]+np.arange(-2000,2500)].transpose(1,0,2)
    del z,x
    return pack(k,pre,trials,labels,h,row['bytes'],destination)


def lee(k):
    row,h=info(k)
    assert k.endswith('-2-train')and row['dataset']==MI
    original=BASE/'s573raw'/MI/row['file']
    path=original if original.exists()else RAW/MI/row['file']
    if path!=original:
        if not RAW.resolve().is_relative_to(BASE.resolve()):raise ValueError('Unsafe scratch')
        assert retrieve((RAW,row))['sha256']==h
    assert h==sha(path) and path.stat().st_size==row['bytes']
    out=phase(k,path,h,row)
    if path!=original:
        assert not path.is_symlink() and path.resolve().is_relative_to(RAW.resolve())and h==sha(path)
        path.unlink()
    return out


def capture(g,lo,hi,workers):
    keys=[k for _,k,_ in triples(g)if lo<=int(k.split('-')[1])<=hi]
    left=[k for k in keys if not name(k).exists()]
    print(g,len(keys),'to retrieve',len(left),flush=True)
    with ProcessPoolExecutor(max_workers=workers)as pool:
        for r in pool.map(shu if g==SHU else lee,left):print(*r,flush=True)


def summary(g):
    paths=[];sizes=[];err=[];n=[]
    for _,k,_ in triples(g):
        paths.append(name(k))
        with np.load(name(k))as z:
            assert z['sites'].tolist()==MOTOR
            a=info(k)[1]if g==LEE else json.loads((TS/'meta'/(k+'.json')).read_text())['digital']
            assert a==z['source'].item()
            assert z['quiet'].shape==(10,6,6)and z['task'].shape==(len(target(k)),6,6)
            sizes.append(int(z['size']));err.append(z['ref']);n.append(len(z['task']))
    assert max(np.max(t)for t in err)<2e-10
    return dict(panel=g,events=sum(n),bytes_checked=sum(sizes),**dict(zip(
        ('stored_rest','stored_task','direct_rest','direct_task'),np.max(err,0))),**digest(paths))


if __name__=='__main__':
    if sys.argv[1]=='seal':tab(739,'inputs',[summary(g)for g in (SHU,LEE)])
    else:capture(sys.argv[1],*map(int,sys.argv[2:]))
