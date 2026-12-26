"""S380–382. Extract views from public source files in private volatile staging.
Target sidecar and all answer-related states never enter the schedule view.
"""
import os
import sys
import json
import re
import numpy as np
import pandas as pd
from scipy.io import loadmat
from erp_controls import BASE, SOURCE, chunks, pilot, sha
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

COMMON=('Fz','Cz','P3','Pz','P4','PO7','PO8','Oz')
OUT=BASE/'s380views'


def parse_edf(blob):
    """Explicit standard EDF+ calibration. Ignore annotation samples."""
    size=int(blob[184:192])
    nrec=int(blob[236:244])
    duration=float(blob[244:252])
    n=int(blob[252:256])
    offset=256
    def col(width,kind=str):
        nonlocal offset
        lo=offset;offset+=width*n
        return [kind(blob[i:i+width].decode('latin1').strip())for i in range(lo,offset,width)]
    names=col(16)
    col(80);units=col(8)
    pmin,pmax,dmin,dmax=[np.array(col(8,float)) for _ in range(4)]
    col(80)
    count=np.array(col(8,int))
    col(32)
    assert offset==size and nrec>0 and duration>0
    data=np.frombuffer(blob,dtype='<i2',offset=size)
    assert len(data)==nrec*sum(count)
    rec=data.reshape(nrec,-1)
    take=np.array([i for i,name in enumerate(names)if name!='EDF Annotations'])
    assert np.ptp(count[take])==0 and np.allclose(count[take]/duration,256,atol=.05)
    ticks=count[take[0]]
    pos=np.r_[0,count.cumsum()]
    assert len(set(names[i] for i in take))==len(take)
    def physical(i):
        z=rec[:,pos[i]:pos[i+1]].ravel().astype(float)
        return (z-dmin[i])*((pmax[i]-pmin[i])/(dmax[i]-dmin[i]))+pmin[i]
    def state(k):
        a=physical(names.index(k))
        assert np.max(np.abs(a-np.rint(a)))<.04
        return np.rint(a).astype(int)
    coords={}
    for i,name in enumerate(names):
        m=re.search(r'_(\d+)_(\d+)$',name)
        if not m:continue
        xy=tuple(int(x) for x in m.groups())
        if xy in coords:raise ValueError('repeated coordinate')
        coords[xy]=i
    r=max(t[0] for t in coords);c=max(t[1]for t in coords)
    assert r*c==len(coords) and (r,c) in [(6,6),(9,8)]
    stim=state('StimulusBegin')
    t=np.flatnonzero(np.diff(stim,prepend=0)>0)
    assert len(t) and set(stim).issubset({0,1})
    masks=np.stack([np.rint(physical(coords[q])[t]).astype(int)for q in sorted(coords)],axis=1)
    assert set(np.unique(masks)).issubset({0,1})
    phase=state('PhaseInSequence')
    selected=state('SelectedTarget')
    current=state('CurrentTarget')
    flags=state('StimulusType')
    begin=np.flatnonzero(np.diff((phase==2).astype(int),prepend=0)==1)
    end=np.flatnonzero(np.diff((phase==2).astype(int),append=0)==-1)+1
    assert len(begin)==len(end)
    lab=np.full(len(t),-1,dtype=int)
    cue=[];picked=[];answers=[];reason=[]
    for j,(lo,hi,stop) in enumerate(zip(begin,end,np.r_[begin[1:],len(phase)])):
        ii=np.flatnonzero((t>=lo)&(t<hi));lab[ii]=j
        what=np.unique(current[t[ii]])
        # First nonzero *output* in the post phase. Never use to parse commands.
        after=selected[hi:stop]
        z=np.unique(after[after>0])
        if len(z)==0:
            old=selected[max(lo,hi-1)]
            z=[old] if old>0 else []
        picked.append(z[0]-1 if len(z)==1 else -1)
        q=int(what[0])-1 if len(what)==1 else -1
        cue.append(q)
        eventflags=flags[t[ii]]
        answers.append(len(ii))
        if len(ii)==0:note='empty'
        elif q<0 or q>=r*c:note='no_single_instruction'
        elif not np.array_equal(masks[ii,q],eventflags):note='flag_discrepancy'
        elif np.any(masks[ii].sum(1)==0):note='unmarked_stimulus'
        else:note='usable'
        reason.append(note)
    signal=np.stack([physical(names.index('EEG_'+site)) for site in COMMON],axis=1)
    assert len(signal)==nrec*ticks and np.isfinite(signal).all()
    obs=dict(tick=t,mask=masks.astype(np.uint8),trial=lab,shape=np.array([r,c]),
             rate=256,channels=COMMON)
    labels=dict(cue=np.array(cue),selected=np.array(picked),flags=flags[t],
                status=np.array(reason),events=np.array(answers))
    return signal,obs,labels


def eeg_view(signal,obs):
    """50 ms boxcar means over [-200,600) ms. Mark unsupported epochs separately."""
    t=obs['tick']
    edges=np.ceil(np.arange(-4,13)*int(obs['rate'])/20).astype(int)
    a=t[:,None]+edges[None,:]
    good=(a[:,0]>=0)&(a[:,-1]<=len(signal))
    z=np.full((len(t),16,signal.shape[1]),np.nan,dtype='float32')
    cs=np.concatenate([np.zeros((1,signal.shape[1])),signal.cumsum(axis=0,dtype=float)],axis=0)
    w=np.diff(cs[a[good]],axis=1)/np.diff(edges)[None,:,None]
    z[good]=(w-w[:,:4].mean(axis=1,keepdims=True)).astype('float32')
    return dict(x=z,supported=good)


def dump_npz(path,**data):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    with np.load(tmp,allow_pickle=False)as a:
        for k in a:
            if a[k].dtype.kind=='f':assert np.array_equal(a[k],data[k],equal_nan=True)
            else:assert np.array_equal(a[k],data[k])
    tmp.replace(path)


def extract(g,j,store=True):
    group='%s-%02d'%(g,j)
    records=pilot(g) if not j else chunks(g,j)
    target=OUT/group
    target.mkdir(parents=True,exist_ok=True)
    def one(pair):
        i,item=pair
        path=SOURCE/group/item['path']
        b=path.read_bytes()
        assert sha(b)==item['sha256']
        if g=='EP':signal,v,y=parse_ep(b)
        elif g=='SP':signal,v,y=parse_speier(b)
        else:signal,v,y=parse_edf(b)
        ix='%03d'%i
        q=eeg_view(signal,v)
        if store:
            dump_npz(target/(ix+'-x.npz'),**q)
            dump_npz(target/(ix+'-s.npz'),**v)
            dump_npz(target/(ix+'-y.npz'),**y)
        return dict(index=i,source=item['path'],sha256=item['sha256'],size=len(b),pilot=item in sample,
                  trials=len(y['status']),usable=int((y['status']=='usable').sum()),events=len(v['tick']),
                  outside=int((v['trial']<0).sum()),no_eeg=int((~q['supported']).sum()),
                  selected=int((y['selected']>=0).sum()),reason='|'.join(sorted(set(y['status']))))
    sample=pilot(g)
    with ThreadPoolExecutor(3) as pool:
        out=pd.DataFrame(list(pool.map(one,enumerate(records))))
    if store:out.to_csv(target/'receipt.csv',index=False)
    print(group,len(out),out[['trials','usable','events','outside','no_eeg','selected']].sum().to_dict(),
          out.reason.value_counts().to_dict(),flush=True)
    return out


if __name__=='__main__':
    for param in sys.argv[1:]:
        g,j=param.split('-')
        extract(g,int(j))
