"""S277b / S281b. All declared appliance streams. No inferred behavioral labels.

Run on a restored private Drive tree with ms/Appliance-XX/sourcedata/... .
Store the returned time series and placement rows only in a private directory.
"""
import csv
import hashlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat, whosmat

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(r'Dat_sub(\d+)/sub(\d+)_(Testing|Training)(\d*)(_dummy)?\.mat$')


def digest(x):
    return hashlib.sha256(x).hexdigest()


def catalog():
    with (ROOT/'catalog/source_Appliance.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({x['repository'] for x in rows}) == 4354
    return rows


def checked(base, r):
    raw = (base/r['dataset']/r['file']).read_bytes()
    assert len(raw) == int(r['bytes'])
    assert 'sha256:'+digest(raw) == r['identity']
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == r['author_blob']
    return raw


def describe(r):
    m = PAT.search(r['repository'])
    if not m:
        return None
    a,b,ph,i,dm = m.groups()
    assert int(a) == int(b)
    g = r['dataset'][-2:]
    phase = ('Q' if ph == 'Testing' else 'L') if i else 'C'
    key = f"{g}{int(a):02d}{phase}{int(i or '0'):02d}"+('D' if dm else '')
    return SimpleNamespace(g=g, person=int(a), phase=phase, trial=int(i or 0), dummy=bool(dm),
                           key=key, meta=r)


def read(base, f):
    r = f.meta
    values = loadmat(io.BytesIO(checked(base,r)),variable_names=['sig_vec','sig','trigger','trig','trigger_re'])
    sx,tx = ('sig','trig') if f.phase=='C' else ('sig_vec','trigger')
    x = np.ascontiguousarray(values[sx].T)
    t = values[tx].reshape(-1)
    re_t = values.get('trigger_re')
    n,c = x.shape
    assert c==(25 if f.g=='AC' else 31) and n==len(t)
    assert x.dtype == '<f4' and t.dtype == np.uint8,(f.key,x.dtype,t.dtype)
    if re_t is not None:
        re_t=re_t.reshape(-1)
        assert len(re_t)==n and re_t.dtype==np.uint8
    source=[f.key,r['repository'],int(r['bytes']),n,c,int(np.count_nonzero(t)),0,n%25,
            500,sx,7,tx,2,r['identity'][7:],r['author_blob']]
    return SimpleNamespace(**vars(f),x=x,t=t,re_t=re_t,source=source)


def sparse(key,t):
    return [[key,int(j),int(t[j])] for j in np.flatnonzero(t)]


def memory_row(f):
    return dict(source=f.source,clock=sparse(f.key,f.t),
                hashes=[digest(f.x),digest(f.t)],
                auxiliary=None if f.re_t is None else sparse(f.key,f.re_t))


def overlap(a,b):
    """Longest suffix-prefix in whole multichannel ticks. Check every byte."""
    x,y=a.x,b.x
    if (x.dtype,x.shape[1])!=(y.dtype,y.shape[1]):
        return [a.key,b.key,0,0,0,0,0,0]
    n=min(len(x),len(y))
    assert n
    xx=x[-n:].view(np.dtype((np.void,x.strides[0]))).ravel()
    yy=y[:n].view(np.dtype((np.void,y.strides[0]))).ravel()
    for j in np.flatnonzero(xx==yy[0]):
        m=n-int(j)
        if xx[-1]!=yy[m-1] or not np.array_equal(xx[j:],yy[:m]):
            continue
        assert x[-m:].tobytes()==y[:m].tobytes()
        v,w=a.t[-m:],b.t[:m]
        return [a.key,b.key,1,m,int(np.any(yy[:m]!=yy[0])),int(np.count_nonzero(v|w)),
                int(np.count_nonzero(v!=w)),int(m==len(x)==len(y))]
    return [a.key,b.key,1,0,0,0,0,0]


def all_positions(blob,arr):
    """Require a full column-aligned byte match, including leading and trailing data."""
    assert arr.flags.c_contiguous
    needle=arr.tobytes()
    stride=arr.strides[0]
    assert needle and len(blob)%stride==0
    out=[]
    # Short prefix anchor for fast searches. Verify the entire candidate.
    anchor=needle[:min(32*stride,len(needle))]
    i=0
    while i<=len(blob)-len(needle):
        i=blob.find(anchor,i)
        if i<0:
            break
        if i%stride==0 and blob.startswith(needle,i):
            out.append(i//stride)
        i+=1
    return out


def comparison(x,y):
    assert len(x)==len(y)
    i,j=np.flatnonzero(x),np.flatnonzero(y)
    ordered=bool(np.array_equal(x[i],y[j]))
    diff=i-j if ordered else []
    delta=int(diff[0]) if len(diff) and np.all(diff==diff[0]) else None
    return dict(nonzero_left=len(i),nonzero_right=len(j),ordered=ordered,offset=delta,
                disagreements=int(np.count_nonzero(x!=y)),same_mark=int(np.count_nonzero((x==y)&(x!=0))))


def link(f,parent,blob):
    pos=all_positions(blob,f.x)
    record=dict(id=f.key,parent=parent.key,n=len(f.x),positions=pos)
    if len(pos)==1:
        j=pos[0]
        assert f.x.tobytes()==parent.x[j:j+len(f.x)].tobytes()
        target=parent.t[j:j+len(f.x)]
        record['primary']=comparison(f.t,target)
        if f.re_t is not None:
            record['aux']=comparison(f.re_t,target)
    return record


def process(base,g):
    entries=[r for r in catalog() if r['dataset']=='Appliance-'+g]
    files=list(filter(None,map(describe,entries)))
    assert len(files)==len({f.key for f in files})
    units=[]; pairs=[]; placement=[]; combined=[]; ancillary=[]; meta=[]
    for r in entries:
        if describe(r) is not None:
            continue
        b=checked(base,r)
        schema=whosmat(io.BytesIO(b))
        assert Path(r['file']).name in {'cal_sig.mat','param.mat'}
        if Path(r['file']).name=='cal_sig.mat':
            assert len(schema)==1 and schema[0][0] in {'cal_sig','calsignew'}
            sig=loadmat(io.BytesIO(b))[schema[0][0]]
            ancillary.append([r['repository'],sig.size,digest(np.ascontiguousarray(sig))])
        # Preserve schema only in derived tables. Never print param path or person fields.
        meta.append([Path(r['file']).name,r['identity'],schema])
    prev={}
    for person in sorted({v.person for v in files}):
        one=[v for v in files if v.person==person]
        whole=[v for v in one if v.phase=='C']
        assert len(whole)<=1
        parent=read(base,whole[0]) if whole else None
        data=None
        if parent:
            combined.append(memory_row(parent))
            data=parent.x.tobytes()
        for v in sorted((v for v in one if v.phase!='C'),key=lambda r:(r.phase,r.trial,r.dummy)):
            f=read(base,v)
            units.append(memory_row(f))
            if parent:
                placement.append(link(f,parent,data))
            if f.dummy:
                continue
            a=prev.get(f.phase)
            if a is not None:
                same=a.person==person and f.trial==a.trial+1
                cross=a.person+1==person
                if same or cross:
                    name='next' if same else 'across'
                    pairs.extend([[name,*overlap(a,f)],[name+'_reverse',*overlap(f,a)]])
            prev[f.phase]=f
    assert len(units)+len(combined)+len(meta)==len(entries)
    return dict(units=units,combined=combined,pairs=pairs,placement=placement,
                ancillary=ancillary,metadata=meta)


def save(base,dest,g):
    res=process(base,g)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    p=dest/(g+'.json')
    b=(json.dumps(res,separators=(',',':'))+'\n').encode()
    p.write_bytes(b)
    assert json.loads(p.read_bytes())['units']==res['units']
    print(g,len(res['units']),len(res['pairs']),len(b),digest(b),flush=True)


if __name__=='__main__':
    for g in sys.argv[3:]:
        save(Path(sys.argv[1]),Path(sys.argv[2]),g)
