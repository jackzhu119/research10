"""S142. WBCIC SHU (Yang/Rong). Match all releases by directory AND marker stream.

Only the stored four-second imagery epochs, never the complete raw EEG.
Hash trials before and after pre-processing, across people, sessions and tasks.
"""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.io import loadmat
import sys
from multisite_source import columns,sample,Section,sha,ROOT
from multisite_prepare import write
from yang_members import timeline,TOTAL,key

@lru_cache(maxsize=None)
def members(code):
    v=pd.read_csv(ROOT/'catalog'/'yang'/(code+'.csv'),dtype={'crc32':str}).set_index('file',verify_integrity=True)
    return v

def raw(root,code,name,member=None):
    r=members(code).loc[name];f=root/code/name
    if member and r.member!=member:raise ValueError('Publisher path')
    if sha(f)!=r.sha256 or f.stat().st_size!=r.bytes:raise ValueError('Member hash')
    return f

def channels(root):
    f=raw(root,'Yang-Events','task-motorimagery_channels.tsv')
    labels=pd.read_csv(f,sep='\t').name.str.upper().tolist()
    if len(labels)!=59 or labels.pop(42)!='PZ':raise ValueError('Reference electrode')
    if columns(labels)!=[28,25,29]:raise ValueError('Montage mismatch')
    return columns(labels)

@lru_cache(maxsize=None)
def order(root,a,p):
    from datetime import datetime
    files=[raw(root,'Yang-Events',f'C{a}-{p:03}-{j}.bdf',key(a,p,j,'evt')) for j in [1,2,3]]
    times=[datetime.strptime(f.read_bytes()[168:184].decode(),'%d.%m.%y%H.%M.%S') for f in files]
    if len(set(times))!=3:raise ValueError('Ambiguous date')
    return np.argsort(times)+1

def check(root,a,p,d,code,lead):
    tag=f'C{a}-{p:03}-{d}'
    f=raw(root,code,tag+'.mat',key(a,p,d,'mat'))
    original=order(root,a,p)[d-1]
    t,y,b,c=timeline(raw(root,'Yang-Events',f'C{a}-{p:03}-{original}.bdf',key(a,p,original,'evt')),a)
    z=loadmat(f,simplify_cells=True);v=z['data'];labels=z['labels']
    np.testing.assert_array_equal(labels,y,err_msg=tag)
    if v.shape!=(58,1000,len(labels)) or not np.isfinite(v).all():raise ValueError('Trial array '+tag)
    assert v.dtype==np.dtype('<f4')
    assert np.all(np.diff(t)>4.) and set(y)<=set(range(1,a+1))
    w=sample(v[lead,:,:].transpose(2,0,1),250,np.zeros(len(y),int))
    epochs=[sha256(q.tobytes()).hexdigest() for q in v.transpose(2,0,1)]
    parts=[]
    for block in np.unique(b):
        sel=(y<=2)&(b==block)
        parts.append(Section(d,int(block),y[sel]-1,w[sel],np.rint(1000*t[sel]).astype(int),
                         'imagery',np.full(sum(sel),sum(b==block)!=20*a),int(sum(b==block))))
    q=dict(dataset=f'SHU{a}',person=p,visit=d,exact=len(labels),left=int(sum(y==1)),right=int(sum(y==2)),
           foot=int(sum(y==3)),blocks=len(parts),permuted=int(original!=d),different_name=int(a==2 and p>=11),
           sequence=sha256(np.asarray(y,'<i2').tobytes()).hexdigest(),raw_session=sha256(v.tobytes()).hexdigest())
    return parts,epochs,q,v[lead,:,:2]

def unit(root,code,a,p):
    place=root/'derived';lead=channels(root)
    parts=[];epochs=[];reports=[];reference=[]
    for d in [1,2,3]:
        h,x,r,m=check(root,a,p,d,code,lead);reference.append(m);parts.extend(h);epochs.extend(x);reports.append(r)
    masks,signals,receipt=write(f'SHU{a}',p,parts,place)
    folder=place/'validation';folder.mkdir(exist_ok=True,parents=True)
    file=folder/f'C{a}-{p:03}.npz'
    np.savez_compressed(file,reference=np.stack(reference),full=np.array(epochs),hand=np.array([s[2] for s in signals]),
        days=pd.DataFrame(reports).to_records(index=False).astype(
        [(k,'U64' if isinstance(v,str) else 'i8') for k,v in reports[0].items()]),
        receipt=pd.DataFrame([receipt]).to_records(index=False).astype(
        [(k,'U64' if isinstance(v,str) else 'i8') for k,v in receipt.items()]))

def finish(root,dest,others):
    dest.mkdir(parents=True,exist_ok=True);folder=root/'derived'
    receipts=[];review=[];full=set();hand=set()
    for a in TOTAL:
        for p in range(1,TOTAL[a]+1):
            with np.load(folder/'validation'/f'C{a}-{p:03}.npz',allow_pickle=False) as z:
                for k,base in [('full',full),('hand',hand)]:
                    for signal in z[k]:
                        if signal in base:raise ValueError('Repeated trial '+k)
                        base.add(signal)
                receipts.extend(z['receipt']);review.extend(z['days'])
    info=pd.DataFrame.from_records(review,columns=review[0].dtype.names)
    if not info.raw_session.is_unique:raise ValueError('Repeated session')
    receipt=pd.DataFrame.from_records(receipts,columns=receipts[0].dtype.names)
    assert len(full)==info.exact.sum() and len(hand)==receipt.valid.sum()==receipt.rows.sum()
    receipt.to_csv(folder/'Common135'/'receipts.csv',index=False)
    from local_balance import cohorts
    check=set()
    for ds,p,v in cohorts(others):
        for w in v['wave']:
            key=sha256(w.astype('<f4',copy=False).tobytes()).hexdigest()
            if key in check or key in hand:raise ValueError('Prior overlap')
            check.add(key)
    assert len(check)==73802
    g=info.groupby('dataset');out=g[['exact','left','right','foot','blocks','different_name','permuted']].sum()
    out['distinct_raw']=g.raw_session.nunique();out['sequences']=g.sequence.nunique()
    out['people']=g.person.nunique();out['visits']=g.person.size()
    out['matched_to_prior']=0;out['prior_checked']=len(check)
    out.to_csv(dest/'alignment.csv');print(out.to_string())

if __name__=='__main__':
    base=Path(sys.argv[1]);code=sys.argv[2]
    if code=='finish':finish(base,Path(sys.argv[3]),list(map(Path,sys.argv[4:])))
    else:
        a,lo,hi=map(int,sys.argv[3:])
        for p in range(lo,hi+1):unit(base,code,a,p)
        print(code,'validated',hi-lo+1)
