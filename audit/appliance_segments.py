"""S281c. Deterministic exhaustive detection of exact common segments.

In every run of at least 2L-1 consecutive sample vectors, at least one
complete length-L interval begins at a multiple of L. Index these intervals
in one recording against every possible start in another. The numeric key
is a necessary condition only. Expand matching diagonals and check every
channel, every tick and each original value without quantization. An index
collision can cost computation but cannot cause a false match.
"""
import io
import json
import os
import re
import sys
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from appliance import ROOT,write_tables
from appliance_native import catalog,checked,describe

L=250


def reference(r):
    a=describe(r)
    if a:
        return a.key
    if r['file'].endswith('cal_sig.mat'):
        return r['dataset'][-2:]+f"{int(re.search('Dat_sub([0-9]+)',r['repository'])[1]):02d}B00"


def measured(base,row):
    z=loadmat(io.BytesIO(checked(base,row)),variable_names=['sig','sig_vec','cal_sig','calsignew'])
    v=[v for k,v in z.items()if not k.startswith('_')]
    assert len(v)==1
    x=np.ascontiguousarray(v[0].T)
    assert x.shape[1] in (25,31) and np.isfinite(x).all() and x.dtype in ('<i4','<f4','<f8')
    # Float64 exactly represents each possible integer and binary32 value.
    assert np.array_equal(x.astype('f8').astype(x.dtype),x)
    return x


def keys(x,l=L):
    # On equality, even signed zeros compare equal. Convert before indexing.
    n=len(x)-l+1
    r=np.zeros(max(n,0),dtype=np.uint64)
    for j,off,m in [(0,0,11939),(2,l//2,44507),(-1,l-1,63577)]:
        u=np.asarray(x[off:off+n,j],dtype='<f8')+0.
        r^=u.view('<u8')*np.uint64(m)
    return r


def diagonals(seq,l=L):
    """A candidate is an ordered file pair plus an offset, never an identity."""
    tags=np.concatenate([a[::l] for a in seq])
    who=np.repeat(np.arange(len(seq)),[len(a[::l])for a in seq])
    when=np.concatenate([np.arange(0,len(a),l)for a in seq])
    order=np.argsort(tags);tags=tags[order]
    seen=set()
    for i,h in enumerate(seq):
        if not len(h):continue
        lo=np.searchsorted(tags,h)
        keep=np.flatnonzero(tags[np.minimum(len(tags)-1,lo)]==h)
        hi=np.searchsorted(tags,h[keep],side='right')
        for u,end in zip(keep,hi):
            for p in order[lo[u]:end]:
                j=int(who[p])
                if j<i:seen.add((j,i,int(u-when[p])))
    return sorted(seen)


def maximal(x,y,delta,l=L):
    start=max(0,-delta)
    stop=min(len(x),len(y)-delta)
    if stop-start<2*l-1:return []
    xx=x[start:stop];yy=y[start+delta:stop+delta]
    # Avoid NumPy integer to float32 comparison in mixed arrays.
    v=np.all(xx.astype('f8')==yy.astype('f8'),axis=1)
    edges=np.flatnonzero(np.diff(np.r_[False,v,False]))
    out=[]
    for a,b in edges.reshape(-1,2):
        if b-a<2*l-1:continue
        assert np.array_equal(xx[a:b].astype('f8'),yy[a:b].astype('f8'))
        out.append((int(start+a),int(start+a+delta),int(b-a),int(np.any(xx[a:b]!=xx[a]))))
    return out


def run(base,private):
    refs={reference(v):v for v in catalog()if reference(v)}
    assert len(refs)==4344
    cal=[];matches=[];tables=[]
    @lru_cache(maxsize=5)
    def fetch(i):
        return measured(base,refs[i])
    for c in (25,31):
        names=[i for i in sorted(refs)if (25 if i.startswith('AC')else 31)==c]
        seq=[];total=0
        for key in names:
            x=fetch(key)
            assert x.shape[1]==c and len(x)>=2*L-1
            seq.append(keys(x));total+=len(x)
            if key[4]=='B':
                cal.append((key[:2],len(x),c,x.dtype.name,int((np.ptp(x,axis=0)>0).sum()),float(np.max(np.abs(x)))))
        diag=diagonals(seq)
        del seq
        print('candidates',c,len(diag),flush=True)
        for a,b,delta in diag:
            i=names[a];j=names[b]
            for p,q,n,vary in maximal(fetch(i),fetch(j),delta):
                matches.append(dict(i=i,j=j,start_i=p,start_j=q,ticks=n,changing=vary))
        tables.append(dict(channels=c,files=len(names),samples=total,pairs=len(names)*(len(names)-1)//2,
                           checked_offsets=len(diag),anchor=L,guaranteed_length=2*L-1))
    private.mkdir(parents=True,exist_ok=True)
    (private/'intervals.json').write_text(json.dumps(matches,separators=(',',':')))
    fmt=defaultdict(list)
    for z in matches:
        i,j=z['i'],z['j']
        key=(i[:2],j[:2],i[4],j[4],int(i[:4]==j[:4]))
        fmt[key].append(z)
    out=[]
    for (a,b,i,j,same),v in sorted(fmt.items()):
        out.append(dict(group_a=a,group_b=b,phase_a=i,phase_b=j,same_record_id=same,
                        pairs=len(set((r['i'],r['j'])for r in v)),intervals=len(v),
                        total_pair_ticks=sum(r['ticks']for r in v),longest=max(r['ticks']for r in v),
                        changing=sum(r['changing']for r in v)))
    allt=[]
    for g in sorted(set(a[0]for a in cal)):
        w=[a for a in cal if a[0]==g]
        allt.append(dict(g=g,n=len(w),min_t=min(v[1]for v in w),max_t=max(v[1]for v in w),channels=w[0][2],
                         types='|'.join(sorted(set(v[3]for v in w))),varying_min=min(v[4]for v in w),
                         varying_max=max(v[4]for v in w),min_abs_peak=min(v[5]for v in w),max_abs_peak=max(v[5]for v in w)))
    write_tables(ROOT/'results/S281',dict(scan=tables,matching=out,calibration_structure=allt))
    print('verified intervals',len(matches),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
