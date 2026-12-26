"""S283. Screen-free summary windows computed from native, verified data only.

Run after placing publisher-pinned raw batches on private Drive. Source
events are parsed without dropping repeated marker IDs. Group markers 21 and
22 define a common coordinate. Never use a 1xx code to center a signal.
"""
from pathlib import Path
from collections import Counter
import json,os,re,sys,hashlib
import numpy as np
import pandas as pd
from speller_native import K,NS,FULL,frames,markers,stem,decode
from replay_raw import part,dirname
from replay_inputs import verify,pin

SCALP=np.array([j for j in range(32)if j!=19])
BINS=np.arange(7)*100
HORIZONS=[17,34,68]

def header(file):
    rows=file.read_text(encoding='utf-8-sig').splitlines()
    fields=dict(e.split('=',1)for e in rows if '='in e and not e.startswith(';'))
    assert fields['DataOrientation']=='MULTIPLEXED'
    assert fields['NumberOfChannels']=='37'and fields['SamplingInterval']=='1000'
    assert fields['BinaryFormat']=='INT_16'
    ch=[fields['Ch'+str(j)].split(',')for j in range(1,38)]
    assert ch[19][0]=='EOGvu' and ch[36][0]=='x_Optic'
    assert all(float(r[2])==.1 for r in ch[:32])
    return tuple(u[0]for u in ch[:32])

def signals(raw,t,post):
    """Integer sums first. A fixed CAR is linear. No trialwise normalization."""
    if raw.ndim!=2 or raw.shape[1]!=37 or raw.dtype!='<i2':raise ValueError
    baseline,offset=(-100,50) if post else (-1000,-850)
    starts=t[:,None]+np.r_[baseline,offset+BINS]
    valid=(starts.min(1)>=0)&(starts.max(1)+100<=len(raw))
    # int64 also avoids prefix accumulation overflows. Use a direct gather
    # on these sparse 100-sample intervals to avoid allocating a full stream.
    data=np.zeros((len(t),8,32),dtype=np.int64)
    ok=np.flatnonzero(valid)
    for group in np.array_split(ok,8):
        if len(group):
            data[group]=raw[starts[group,:,None]+np.arange(100),:32].sum(axis=2,dtype=np.int64)
    mean=(data[:,1:]-data[:,:1]).astype('f8')*.001  # 0.1 uV, width 100
    mean[:,:,SCALP]-=mean[:,:,SCALP].mean(axis=2,keepdims=True)
    mean[~valid]=np.nan
    return mean.astype('f4'),valid

def cuts(t,valid):
    """Require the last included sample strictly before the next group marker."""
    assert t.shape==valid.shape==(NS,)
    return np.array([valid&(t+750<=t[h])if h<NS else valid.copy() for h in HORIZONS])

def extract(base,ident,number):
    assert ident in K
    rows=part(base,ident,number)
    src=base/dirname(ident,number)
    native=base/'s282aux'/ident
    out=base/'s283features'/dirname(ident,number)
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    side=[];names=[]
    for item in rows:
        m=re.fullmatch(r'sourcedata/subject(\d+)/matrixSpeller_Block(\d+)_Run(\d+).eeg',item['file'])
        s,b,j=map(int,m.groups());b-=1;j-=1
        name=stem(s,b,j)
        assert name+'.eeg'==item['file']
        f=src/ident/item['file']
        sha=verify(f,item)
        hf=native/(name+'.vhdr');mf=native/(name+'.vmrk')
        names.append(header(hf))
        rows=list(frames(markers(mf)))
        assert len(rows)==FULL
        raw=np.memmap(f,dtype='<i2',mode='r').reshape(-1,37)
        t=np.array([u[0]for u in rows])
        assert len(t)==FULL and np.all(np.diff(t)>0)
        post,p=signals(raw,t,True)
        pre,r=signals(raw,t,False)
        support=p&r
        shape=(7,NS)
        cut=np.stack([cuts(a,v) for a,v in zip(t.reshape(shape),support.reshape(shape))])
        groups=np.array([x[1]for x in rows],dtype=int).reshape(shape)
        ticks=t.reshape(shape)
        file=out/f'w{s:02}-{b}-{j:02}.npz'
        arrays=dict(post=post.reshape(7,NS,7,32),pre=pre.reshape(7,NS,7,32),
                    marker=ticks,keep=cut,groups=groups,post_valid=p.reshape(shape),pre_valid=r.reshape(shape),
                    subject=s,session=b,run=j,channels=np.array(names[-1]),waveform=sha,
                    header=pin(hf.read_bytes()),trigger=pin(mf.read_bytes()))
        np.savez_compressed(file,**arrays)
        with np.load(file,allow_pickle=False)as q:
            for k,v in arrays.items():
                a=q[k]
                assert np.array_equal(a,v,equal_nan=a.dtype.kind=='f')
        side.append(dict(dataset=ident,number=number,subject=s,session=b,run=j,n=len(raw),
          flashes=len(t),post_invalid=int((~p).sum()),pre_invalid=int((~r).sum()),
          chars=int(support.reshape(shape).all(1).sum()),min_within_gap=int(np.diff(ticks).min()),
          min_char_gap=int(np.min(ticks[1:,0]-ticks[:-1,-1])),start=int(t[0]),tail=int(len(raw)-t[-1]),
          peak=int(np.abs(raw[:,:32].astype('i4')).max()),sha=sha,feature_sha=pin(file.read_bytes())))
    assert len(set(names))==1
    d=pd.DataFrame(side)
    d.to_csv(out/'shape.csv',index=False)
    print(ident,number,len(d),d.n.sum(),d.chars.sum(),d.post_invalid.sum(),d.pre_invalid.sum(),flush=True)
    return d

def summary(base):
    tables=[];allfiles=set()
    for k in K:
        t=pd.concat([pd.read_csv(base/'s283features'/dirname(k,j)/'shape.csv')for j in (1,2,3)])
        assert not t.duplicated(['session','subject','run']).any()
        tables.append(dict(dataset=k,runs=len(t),people=t.subject.nunique(),ticks=t.n.sum(),
                        post_invalid=t.post_invalid.sum(),pre_invalid=t.pre_invalid.sum(),complete=t.chars.sum(),
                        flashes=t.flashes.sum(),sha_distinct=t.sha.nunique(),seen_previous=t.sha.isin(allfiles).sum(),
                        min_within=t.min_within_gap.min(),min_between=t.min_char_gap.min(),peak=t.peak.max()))
        allfiles.update(t.sha)
    root=Path(__file__).resolve().parents[1]/'results/S283';root.mkdir(exist_ok=True)
    pd.DataFrame(tables).to_csv(root/'inputs.csv',index=False)

if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='summary':summary(base)
    else:extract(base,sys.argv[2],int(sys.argv[3]))
