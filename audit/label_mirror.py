"""Independently join offline annotations to Zenodo by all samples, no class key."""
from concurrent.futures import ThreadPoolExecutor
import re
import io
import numpy as np
import pandas as pd
from quiet_panel import M,json
from event_designs import object_row
from external_sources import retrieve,checked
from tess_features import prepared,record,tab,BASE,hashfile
from rotation_decomposition import save

ROOT=BASE/'s614mirror'
PREFIX='https://data.nemar.org/nm000312/v1.0.0/'
PIN='554f47e932a69080e77ff50cd973254110ec04ea08add2f35ce717cde41b064c'


def plan():
    manifest=M/'m312.json'
    assert hashfile(manifest)==PIN
    jobs=[object_row(i,PREFIX,'nm000312','10.82901/nemar.nm000312.v1.0.0','CC-BY-4.0')
          for i in json.loads(manifest.read_text())if i['path'].endswith('_events.tsv')]
    assert len(jobs)==113
    return jobs


def get():
    a=plan()
    with ThreadPoolExecutor(6)as pool:
        out=list(pool.map(retrieve,[(ROOT,r)for r in a]))
    print(len(out),sum(r['bytes']for r in out))
    print((ROOT/out[0]['dataset']/out[0]['file']).read_text()[:170])

def signals_d1(t,c,x,names):
    from rest_sources import signals,SEVEN
    from tess_gdf import physical,FS
    from tess_features import norm_windows
    ix=np.flatnonzero(np.isin(c,[769,770]))
    at=np.flatnonzero(np.isin(c,[7691,7701]))
    end=np.flatnonzero(np.isin(c,[7692,7702]))
    assert len(ix)==20 and len(at)==len(end)==20
    assert np.array_equal(c[ix],c[at]//10)
    v=physical(x,names,SEVEN)
    filtered,fs=signals(v,FS)
    assert fs==FS and (t[end]>=t[at]+FS).all()
    def second(where):
        return norm_windows(filtered[:,where[:,None]+np.arange(fs)].transpose(1,0,2))
    start=t[ix]
    raw=filtered[:,start[:,None]+np.arange(4*fs)].transpose(1,0,2)
    from scipy.linalg import helmert
    h=helmert(7)
    b=h@(raw-raw.mean(-1,keepdims=True));z=b@b.swapaxes(1,2)
    cov=z/z.trace(axis1=-1,axis2=-2)[:,None,None]
    assert np.isfinite(cov).all()
    good=(t[ix]<t[at])
    return dict(four=cov,cue=second(t[ix])[good],execution=second(t[at])[good],ordered=good)


def sources():
    out={}
    for r in plan():
        f=ROOT/r['dataset']/r['file']
        checked(f,r)
        table=pd.read_csv(f,sep='\t')
        assert len(table)==20 and table.trial_type.isin(['left_hand','right_hand']).all()
        key=tuple(table['sample'].astype(int))
        assert key not in out
        out[key]=table
    return out


def compare(d):
    from collections import Counter
    from first_order import ROOT as PUBLIC
    from tess_features import tag
    from rest_sources import digest
    from multiday_blind import hashfile
    meta=sources()
    w=prepared(d)
    items=w[w.kind=='offline']
    rows=[]
    for r in items.itertuples():
        raw,signal,names,t,c=record(d,r.j)
        assert raw['sha256']==r.sha256
        cue=np.isin(c,[769,770])
        key=tuple(t[cue].astype(int))
        assert len(key)==20
        b=meta.get(key)
        y=(c[cue]-769).astype('i1')
        entry=dict(d=d,code=r.code,person=r.person,match=int(b is not None),ordered=int(r.ordered),cues=len(key))
        if b is not None:
            left=b.trial_type.values=='left_hand'
            bkey=next(k for k in meta if k==key)
            assert np.array_equal(left,b.value.to_numpy()==1)
            assert (b.duration==4).all()
            np.testing.assert_allclose(b.onset.values*512,np.array(key),atol=1.e-6)
            entry.update(same=int((left==(y==0)).sum()),opposite=int((left==(y==1)).sum()),
              left769=int(np.sum(left&(y==0))),right770=int(np.sum((~left)&(y==1))))
        if d==1:
            u=signals_d1(t,c,signal,names)
            f=ROOT/'views'/(r.code+'.npz')
            save(f,**u)
            entry['fingerprint']=hashfile(f)
        save(ROOT/'labels'/(r.code+'.npz'),y=y,ticks=np.array(key))
        rows.append(entry)
    z=pd.DataFrame(rows)
    z.to_csv(ROOT/f'matched{d}.csv',index=False)
    if d!=2:
        tab(615,'join'+str(d),[dict(arm=d,subjects=z.person.nunique(),records=len(z),ordered=z.ordered.sum(),
               exact=z.match.sum(),cues=z.cues.sum(),left_769=z.left769.sum(),right_770=z.right770.sum(),
               original=z.same.sum(),course=z.opposite.sum())])
    print('verified',d,len(z),z.match.sum(),z.same.sum()if d!=2 else None,flush=True)


if __name__=='__main__':
    import sys
    for cmd in sys.argv[1:]:
        if cmd=='get':get()
        else:compare(int(cmd))
