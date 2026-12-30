"""S667. Exact 24-bit repeats within the locked imagery interval.
No variance threshold, detection algorithm, or excluded control participant.
"""
import hashlib,sys,json
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from shu_archive import BASE,ROOT,RAW,TS,SITES,sha,table,filekey,chunks,save,tab
from shu_clock import header
from typing_packets import digest
from zheng_source import decode

AR=BASE/'s667flat'
SRC=BASE/'s667verify'


def signed(x):
    a=x.astype(np.int32)
    q=a[...,0]+256*a[...,1]+65536*a[...,2]
    return q-16777216*(q>=8388608)


def limits(h):
    def row(j):
        return np.array([int(h[256+64*j+8*i:256+64*j+8*(i+1)])for i in range(64)])
    return row(120),row(128)


def flags(r):
    key=filekey(r)
    f=RAW/(key+'.npz')
    meta=json.loads((TS/'meta'/(key+'.json')).read_text())
    assert sha(f)==meta['digital']
    with np.load(f)as d:
        assert d['sites'].tolist()==SITES and d['relative'].tolist()==[-2000,2500]
        h=d['header'].tobytes()
        n,cols,scale,zero=header(h)
        trials=d['data'];rest=d['rest']
        np.testing.assert_array_equal(cols,d['physical'])
        np.testing.assert_array_equal(scale,d['scale'])
        assert d['source_sha'].item()==meta['bdf']
        assert trials.shape[1:]==(7,4500,3)and rest.shape==(2,7,21000,3)
        # A digital sample is flat iff each of its three bytes never changes.
        eq=(trials[:,:,2500:]==trials[:,:,2500:2501]).all((2,3))
        clean=(trials==trials[:,:,:1]).all((2,3))
        pre=(rest==rest[:,:,:1]).all((2,3))
        x=signed(trials)
        np.testing.assert_array_equal(x,decode(trials))
        np.testing.assert_array_equal(eq,np.ptp(x[:,:,2500:],axis=2)==0)
        np.testing.assert_array_equal(clean,np.ptp(x,axis=2)==0)
        np.testing.assert_array_equal(pre,np.ptp(signed(rest),axis=2)==0)
        lo,hi=limits(h)
        v=x[:,:,2500]
        rails=eq&((v==lo[cols])|(v==hi[cols]))
        assert not (clean&~eq).any()
        save(AR/(key+'.npz'),sites=SITES,tick=d['tick'],constant=eq,whole=clean,quiet=pre,
             codes=np.where(eq,v,0),rail=rails)
    nbad=eq.sum(1)
    return dict(subset='pilot'if r['i']==1 else'held',owner=r['i'],record=key,
          sessions=1,affected_sessions=int(nbad.max()>0),windows=len(x),exact=int((nbad>0).sum()),
          single=int((nbad==1).sum()),multiple=int((nbad>1).sum()),constant_leads=eq.sum(),
          full_leads=clean.sum(),rails=rails.sum(),zero=((v==0)&eq).sum(),
          first_flat=int(pre[0].any()),second_flat=int(pre[1].any()))


def registry():
    q=table()
    return q[(q.panel==2)&(q.kind=='data')].to_dict('records')


def seal():
    rows=registry()
    assert len(rows)==153
    with ProcessPoolExecutor(2)as pool:
        f=pd.DataFrame(list(pool.map(flags,rows)))
    out=[]
    for label,t in f.groupby('subset'):
        z=t.drop(columns=['subset','owner','record']).sum().to_dict()
        out.append(dict(subset=label,people=t.owner.nunique(),affected_people=t.loc[t.exact>0,'owner'].nunique(),**z))
    tab(667,'flags',out)
    tab(667,'seal',[digest(list(AR.glob('*.npz')))])
    g=f[f.exact>0]
    for k in g.record:
        with np.load(AR/(k+'.npz'))as a:
            ids=np.flatnonzero(a['constant'].any(1))
            print(k,len(ids),ids[0],ids[-1],a['constant'].sum(0),np.unique(a['codes'][a['constant']])[:6],flush=True)


def cases():
    assert digest(list(AR.glob('*.npz')))==pd.read_csv(ROOT/'results/S667/seal.csv').iloc[0].to_dict()
    for r in registry():
        with np.load(AR/(filekey(r)+'.npz'))as a:
            if a['constant'].any():yield r


def source(r):
    """Independent read of original full BDF. Verify all 64-channel masks.
    Keep aggregate counts and digital constant flags. No BDF header exported.
    """
    key=filekey(r)
    ref=json.loads((TS/'meta'/(key+'.json')).read_text())
    # Bounded memory: one original member, integrity checked by the source reader.
    b=b''.join(chunks(r,3))
    assert hashlib.sha256(b).hexdigest()==ref['bdf']and len(b)==ref['raw_bytes']==r['raw']
    h=b[:16640];n,cols,scale,zero=header(h)
    buf=np.ndarray((64,n,1000,3),dtype='u1',buffer=b,offset=16640,
                   strides=(3000,192000,3,1))
    with np.load(RAW/(key+'.npz'))as f,np.load(AR/(key+'.npz'))as a:
        np.testing.assert_array_equal(np.frombuffer(h[168:],dtype='u1'),f['header'][168:])
        sites=f['physical']
        ticks=f['tick']
        np.testing.assert_array_equal(ticks,a['tick'])
        t=ticks[:,None]+np.arange(-2000,2500)
        pre=f['anchor'][:,None]+np.arange(21000)
        mat=np.zeros((len(t),64),bool)
        readings=np.zeros((len(t),64),np.int32)
        x=f['data'];quiet=f['rest']
        for j in range(64):
            flat=np.ascontiguousarray(buf[j]).reshape(-1,3)
            raw=flat[t]
            if j in sites:
                m=np.flatnonzero(sites==j).item()
                np.testing.assert_array_equal(raw,x[:,m])
                np.testing.assert_array_equal(flat[pre],quiet[:,m])
            z=np.zeros((*t.shape,4),dtype='u1')
            z[:,:,:3]=raw;z[:,:,3]=(raw[:,:,2]>=128)*255
            v=z.view('<i4')[:,:,0]
            mat[:,j]=np.ptp(v[:,2500:],axis=1)==0
            readings[:,j]=v[:,2500]
        np.testing.assert_array_equal(mat[:,cols],a['constant'])
        np.testing.assert_array_equal(np.where(mat[:,cols],readings[:,cols],0),a['codes'])
        lo,hi=limits(h)
        rail=((readings==lo)|(readings==hi))&mat
        select=mat[:,cols].any(1)
        assert select.any()
        save(SRC/(key+'.npz'),flat=mat,rails=rail,which=cols,values=np.where(mat,readings,0))
        return dict(files=1,bytes=len(b),retained_values=x.size//3+quiet.size//3,trials=len(t),
            exact=select.sum(),all_lead_count=mat[select].sum(),beyond_seven=mat[select].sum()-mat[:,cols].sum(),
            all_rails=rail[select].sum(),other_events=mat[~select].any(1).sum(),
            bad_raw_values=0,bad_masks=0)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='source':
        t=pd.DataFrame([source(r)for r in cases()])
        tab(667,'source',[{**t.sum().to_dict(),**{'hash':digest(list(SRC.glob('*.npz')))['sha256']}}])
    else:raise ValueError()
