"""S286. Controlled construction of display-only RSVP signal windows.
No 2-back flag, assignment, outcome, response time or trial class is saved
in the derived feature files. Native times used here are not predictions.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import sys,re
import numpy as np
import pandas as pd
from attention_design import native,clock,DATA,ROOT,tables,unpack
from replay_raw import part,dirname
from replay_inputs import verify,pin

def header(vhdr):
    fields={}
    for line in vhdr.read_text(encoding='utf-8-sig').splitlines():
        if '='in line and not line.startswith(';'):
            k,v=line.split('=',1)
            fields.setdefault(k,v)
    for k,v in dict(NumberOfChannels='63',SamplingInterval='1000',BinaryFormat='IEEE_FLOAT_32',
        DataFormat='BINARY',DataOrientation='MULTIPLEXED').items():
        if fields[k]!=v:raise ValueError('unexpected '+k)
    ch=[fields[f'Ch{i}'].split(',')for i in range(1,64)]
    labels=tuple(u[0]for u in ch)
    assert len(set(labels))==63 and all(u[3]=='µV'for u in ch)
    scale=np.array([float(x[2])for x in ch])
    assert (scale==.0488281).all()
    return labels,scale

def measure(raw,t,scale,post):
    base,start=(-100,50)if post else(-1000,-850)
    begin=t[:,None]+np.r_[base,start+100*np.arange(7)]
    ok=(begin.min(1)>=0)&(begin.max(1)+100<=len(raw))
    if not ok.all():raise ValueError('incomplete window, report and account for it')
    values=np.empty((len(t),7,len(scale)),dtype='f4')
    # Input is little-endian float, sums are accumulated in double precision.
    for take in np.array_split(np.arange(len(t)),32):
        buf=raw[begin[take,:,None]+np.arange(100)].mean(axis=2,dtype='f8')
        values[take]=(buf[:,1:]-buf[:,:1])*scale
    if not np.isfinite(values).all():raise ValueError('nonfinite feature')
    return values.reshape(96,36,7,len(scale))

def stimulus(df):
    """Build physical masks and pairing by the actual display contents."""
    labels=df[['objectstimnumber','letterstimnumber']].to_numpy(int).reshape(96,36,2)
    repeat=np.zeros_like(labels,dtype=np.int8)
    repeat[:,2:]=labels[:,2:]==labels[:,:-2]
    groups={}
    for j,q in enumerate(labels):
        groups.setdefault(q.tobytes(),[]).append(j)
    pairs=np.array(list(groups.values()),int)
    assert pairs.shape==(48,2)and np.array_equal(np.sort(pairs.ravel()),np.arange(96))
    return labels,repeat,pairs

def extract(base,k,num):
    if k not in DATA:raise ValueError
    d=base/dirname(k,num)
    log=base/'s286features'/dirname(k,num);log.mkdir(parents=True,exist_ok=True)
    entries=dict(tables(base,k))
    report=[]
    for item in part(base,k,num):
        path=item['file'];pid=path.split('/')[0]
        f=d/k/path;sha=verify(f,item)
        key=path.replace('_eeg.eeg','_events.tsv')
        df=unpack(entries[key])
        vhdr,marks,t=native(base,k,key)
        names,scale=header(vhdr)
        c=clock(df,vhdr,marks,t)
        raw=np.memmap(f,dtype='<f4',mode='r').reshape(-1,63)
        post=measure(raw,t,scale,True);pre=measure(raw,t,scale,False)
        labels,m,pairs=stimulus(df)
        dest=log/(pid+'.npz')
        content=dict(post=post,pre=pre,channels=np.array(names),marker=t.reshape(96,36),
            stimulus=labels,repeat=m,pairs=pairs,raw_sha=sha,header=pin(vhdr.read_bytes()),
            trigger=pin(vhdr.with_suffix('.vmrk').read_bytes()))
        np.savez_compressed(dest,**content)
        with np.load(dest,allow_pickle=False)as r:
            for x,v in content.items():np.testing.assert_array_equal(r[x],v)
        report.append(dict(dataset=k,person=pid,group=num,n=len(raw),markers=len(t),
            distinct=len(pairs),tmin=t[0],tail=len(raw)-t[-1],nch=len(names),
            location=pin('|'.join(names).encode()),max_uv=max(np.max(abs(post)),np.max(abs(pre))),
            source=sha,feature=pin(dest.read_bytes()),**c))
    stats=pd.DataFrame(report);stats.to_csv(log/'shape.csv',index=False)
    print(k,num,len(stats),stats.n.sum(),stats.markers.sum(),stats.distinct.sum(),flush=True)

def summary(base):
    src=base/'s286features'
    d=pd.concat([pd.read_csv(src/dirname(k,j)/'shape.csv')for k in DATA for j in range(1,7)])
    assert len(d)==35 and not d.duplicated(['dataset','person']).any()
    assert d.source.nunique()==d.feature.nunique()==len(d)
    a=d.groupby('dataset').agg(records=('person','size'),markers=('markers','sum'),pairs=('distinct','sum'),
       sample_rows=('n','sum'),header_orders=('location','nunique'),earliest=('tmin','min'),least_tail=('tail','min'),
       max_uv=('max_uv','max'),clock_error=('deviation','max'))
    a.to_csv(ROOT/'results/S286/waveforms.csv');print(a)
if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='summary':summary(base)
    else:extract(base,sys.argv[2],int(sys.argv[3]))
