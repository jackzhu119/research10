"""S633. Lossless seven-channel data from 64-channel native BDF in a ZIP64 archive.
The one-second warm-up and two-second lead-in are part of the retained data.
No unmeasured channels are synthesized. The original full file is checksum
verified in an ordered stream, then only required digital windows retained.
"""
import sys,os,json,time,hashlib,struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import helmert
from shu_archive import (BASE,ROOT,META,EV,PILOT,RAW,TS,SITES,sha,table,filekey,chunks,check,
                         markers,save,tab)
from shu_clock import header
from mi_replay import rest,epochs
from rest_sources import signals
from zheng_source import decode


def timing(r):
    ef=EV/(filekey(r)+'.bdf')
    t,y=markers(ef.read_bytes())
    assert (np.diff(t)>0).all()
    ix=np.flatnonzero(np.isin(y,[1,2,3]))
    last=int(np.flatnonzero((y==8)&(t<t[ix[0]]))[-1])
    first=int(np.flatnonzero((y==7)&(t<t[last]))[-1])
    before=t[[first,last]]
    assert min(before[1]-before[0],t[ix[0]]-before[1])>=21000
    block=np.cumsum(y==9)[ix]
    group=r['panel'];w=20*group
    assert set(block)==set(range(5))
    count=np.bincount(block,minlength=5)
    assert max(count)<=w
    trial=np.flatnonzero(np.isin(y,[1,2]))
    side=y[trial]-1
    assert set(side)=={0,1}
    gap=np.diff(t[trial])
    can=(np.diff(trial)==1)&(np.rint(gap/8000.)==1)
    assert (np.diff(t[trial])>4500).all()
    assert np.diff(np.cumsum(y==9)[trial])[can].max()==0
    pre=before[:,None]+np.arange(21000)
    cmd=t[trial,None]+np.arange(-2000,2500)
    assert cmd.min()>pre.max()
    assert not np.isin(3,y)if group==2 else np.isin(3,y)
    pos=np.concatenate([np.arange(x)for x in count])
    valid=count[block]==w
    assert len(pos)==len(ix)
    syntax=dict(hand=side,can=can,ordinal=trial,tick=t[trial],group=np.cumsum(y==9)[trial],
          long=int(((np.diff(trial)==1)&~can).sum()),complete=int(np.all(count==w)),
          clean=int(len(y)==100*group+6 and np.all(count==w) and y[0]==7 and y[1]==8),
          labels=y[ix],entire_block=block,rank=pos,complete_block=valid,slots=t[ix],
          anchors=before,marks=np.array([first,last]))
    return pre,cmd,syntax


def stream(r,width):
    k=filekey(r)
    f=PILOT/('c'+str(r['panel'])+'.bdf')
    use=(r['i']==1 and r['visit']==1 and f.is_file())
    def source():
        if use:
            with f.open('rb')as q:
                while True:
                    b=q.read(4*2**20)
                    if not b:break
                    yield b
        else:yield from chunks(r,width)
    h=None;part=b'';at=0;finger=hashlib.sha256()
    crc=0;count=0
    for b in source():
        finger.update(b);crc=zlib.crc32(b,crc);count+=len(b)
        if h is None:
            h=b[:16640];n,cols,scale,zero=header(h)
            assert 16640+192000*n==r['raw'] and len(cols)==7
            raw=np.empty((n,7,1000,3),'u1')
            b=b[16640:]
        v=part+b
        m=len(v)//192000
        z=np.frombuffer(v,dtype='u1',count=m*192000).reshape(m,64,1000,3)
        raw[at:at+m]=z[:,cols]
        at+=m
        part=v[m*192000:]
    assert not part and at==n and crc==r['crc'] and count==r['raw']
    return h,raw.transpose(1,0,2,3).reshape(7,-1,3),finger.hexdigest()


def physical(block,scale,zero):
    # Input shape epoch x site x time x 3 (little endian).
    d=decode(block)
    # Second decoder via sign-extension over an independent subset.
    xx=block[::13]
    s=np.zeros(xx.shape[:-1]+(4,),dtype='u1')
    s[...,:3]=xx;s[...,3]=(xx[...,2]>127)*255
    np.testing.assert_array_equal(s.view('<i4')[...,0],d[::13])
    return d*scale[None,:,None]+zero[None,:,None]


def independently(z):
    x=helmert(7)@(z-z.mean(2,keepdims=True))
    a=x@x.swapaxes(1,2)
    return a/a.trace(axis1=1,axis2=2)[:,None,None]


def transform(block,cal,scale,zero):
    quiet=physical(cal,scale,zero)
    task=physical(block,scale,zero)
    assert task.shape[1:]==(7,4500)and quiet.shape==(2,7,21000)
    payload={}
    for j,k in enumerate(['first','second']):
        q=rest(quiet[j],SITES,1000)
        z,fs=signals(quiet[j],1000)
        b=independently(z[:,fs:].reshape(7,20,fs).transpose(1,0,2))
        np.testing.assert_allclose(q,b,atol=1.e-11)
        payload[k]=q
    for offset,k in [(0,'task'),(1500,'late')]:
        u=task[:,:,offset:offset+3000]
        a=epochs(u,SITES,1000)
        z,fs=signals(u,1000)
        b=independently(z[:,:,-fs:])
        np.testing.assert_allclose(a,b,atol=1.e-11)
        assert np.isfinite(a).all()
        payload[k]=a
    return payload


def run_one(r,width=4):
    key=filekey(r);rawfile=RAW/(key+'.npz')
    meta=TS/'meta'/(key+'.json')
    pre,cmd,truth=timing(r)
    f=TS/'signal'/(key+'.npz');ans=TS/'truth'/(key+'.npz')
    if meta.is_file():
        m=json.loads(meta.read_text())
        assert sha(f)==m['signal'] and sha(ans)==m['truth']
        if rawfile.is_file():assert sha(rawfile)==m['digital']
        return m
    h,raw,full=stream(r,width)
    n,cols,scale,zero=header(h)
    assert cmd.max()<n*1000
    rawtask=raw[:,cmd].transpose(1,0,2,3)
    rawrest=raw[:,pre].transpose(1,0,2,3)
    del raw
    # All 24 bits are kept. No patient fields of the BDF header are copied.
    hh=np.frombuffer(h[:8]+bytes(160)+h[168:],dtype='u1')
    save(rawfile,header=hh,data=rawtask,rest=rawrest,sites=SITES,scale=scale,zero=zero,
                source_sha=full,physical=cols,relative=np.array([-2000,2500]),anchor=truth['anchors'],tick=truth['tick'])
    return make_views(r,h,full,rawtask,rawrest,truth)


def make_views(r,h,full,rawtask,rawrest,truth):
    key=filekey(r);rawfile=RAW/(key+'.npz')
    meta=TS/'meta'/(key+'.json')
    f=TS/'signal'/(key+'.npz');ans=TS/'truth'/(key+'.npz')
    n,cols,scale,zero=header(h)
    assert 16640+192000*n==r['raw']
    assert rawtask.shape==(len(truth['tick']),7,4500,3)
    assert rawrest.shape==(2,7,21000,3)
    obs=transform(rawtask,rawrest,scale,zero)
    save(f,**obs)
    save(ans,**truth)
    log=dict(key=key,group=r['panel'],pilot=int(r['i']==1),person=r['i'],visit=r['visit'],bdf=full,
        raw_bytes=r['raw'],compressed_bytes=r['packed'],secs=n,retained=rawfile.stat().st_size,digital=sha(rawfile),
        events=sha(EV/(key+'.bdf')),truth=sha(ans),signal=sha(f),n=len(truth['tick']),ordered=int(truth['can'].sum()),
        clean=truth['clean'],complete=truth['complete'],time=h[168:184].decode('latin1'),sites=cols.tolist())
    meta.parent.mkdir(exist_ok=True,parents=True)
    meta.write_text(json.dumps(log,sort_keys=True))
    return log


def restore_digital(r):
    """Recreate both views after restoring hash-verified source windows.
    No full-file download or use of responses. The upstream hash is retained.
    """
    key=filekey(r);f=RAW/(key+'.npz')
    pre,cmd,truth=timing(r)
    with np.load(f,allow_pickle=False)as q:
        h=q['header'].tobytes()
        n,cols,scale,zero=header(h)
        assert cmd.max()<n*1000 and h[8:168]==bytes(160)
        assert list(q['sites'])==SITES
        for label,value in [('physical',cols),('anchor',truth['anchors']),('tick',truth['tick']),
                            ('relative',[-2000,2500]),('scale',scale),('zero',zero)]:
            np.testing.assert_array_equal(q[label],value)
        b=q['source_sha'].item()
        assert len(b)==64 and len(bytes.fromhex(b))==32
        a,c=q['data'],q['rest']
        assert a.dtype==c.dtype==np.uint8
    return make_views(r,h,b,a,c,truth)


def replay(r):
    key=filekey(r)
    log=json.loads((TS/'meta'/(key+'.json')).read_text())
    f=RAW/(key+'.npz')
    assert sha(f)==log['digital']and sha(EV/(key+'.bdf'))==log['events']
    with np.load(f)as q:
        n,cols,scale,zero=header(q['header'].tobytes())
        assert n==log['secs'] and q['source_sha'].item()==log['bdf'] and list(q['sites'])==SITES
        _,_,t=timing(r)
        for j in ('tick','anchors'):np.testing.assert_array_equal(q['anchor'if j=='anchors'else j],t[j])
        obs=transform(q['data'],q['rest'],scale,zero)
    with np.load(TS/'signal'/(key+'.npz'))as reference:
        assert set(reference)==set(obs)
        for k,v in obs.items():np.testing.assert_allclose(v,reference[k],rtol=0,atol=1.e-11)
    return True


def jobs(g,lo,hi):
    q=table()
    return q[(q.panel==g)&(q.kind=='data')&q.i.between(lo,hi)].sort_values(['i','visit']).to_dict(orient='records')


def work(g,lo,hi,mode):
    start=time.monotonic()
    for r in jobs(g,lo,hi):
        if mode=='pilot'and r['visit']!=1:continue
        print('process',filekey(r),round(time.monotonic()-start),flush=True)
        if mode!='replay':
            m=restore_digital(r)if mode=='restore'else run_one(r)
            print('source verified',m['key'],m['raw_bytes'],m['n'],m['retained'],flush=True)
        if mode!='extract':assert replay(r)
    print('done',g,lo,hi,round(time.monotonic()-start),flush=True)


if __name__=='__main__':work(*map(int,sys.argv[1:4]),sys.argv[4])
