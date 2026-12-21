"""S135 private training files, source diagnostics and aggregate receipts."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import sys,argparse
from multisite_source import (native_path,legacy_index,legacy,hust,pan,bnci,farabbi,sha,NATIVE,CORE,LEGACY)

def combine(parts):
    data={}
    def add(name,v):data.setdefault(name,[]).append(v)
    for s in parts:
        n=len(s.y)
        if not n:continue
        assert s.wave.shape==(n,3,500) and np.all(np.diff(s.order)>0)
        assert set(s.y)<={0,1}
        add('wave',np.asarray(s.wave,'f4'))
        add('y',np.asarray(s.y,'i1'))
        add('visit',np.full(n,s.visit,'i2'))
        add('run',np.full(n,s.run,'i2'))
        add('phase',np.repeat(s.phase,n))
        add('event',np.asarray(s.order,'i8'))
        add('flag',np.asarray(s.flags,bool) if s.flags is not None else np.zeros(n,bool))
    a={k:np.concatenate(v) for k,v in data.items()}
    n=len(a['y'])
    assert all(len(u)==n for u in a.values())
    a['valid']=np.isfinite(a['wave']).all((1,2))
    a['index']=np.arange(n)
    return a

def crosswalk(mat,archived):
    out=[]
    for s,k in zip(mat,archived,strict=True):
        assert (s.visit,s.run)==(k.visit,k.run)
        assert len(k.y)==len(s.y)
        ok=np.isfinite(k.wave).all((1,2))&np.isfinite(s.wave).all((1,2))
        x=s.wave[ok].astype(float);z=k.wave[ok].astype(float)
        residual=x-z
        scale=np.linalg.norm(z)
        corr=(x*z).sum()/np.linalg.norm(x)/scale
        lag=k.order-s.order
        out.append(dict(events=len(k.y),wave=len(x),labels=(k.y!=s.y).sum(),flags=(k.flags!=s.flags).sum(),
                        deltas=(np.diff(lag)!=0).sum(),cosine=corr,relative=np.linalg.norm(residual)/scale,
                        identical=np.all(x==z,axis=(1,2)).sum()))
    return out

def write(ds,p,parts,root):
    name=f'{ds}-{p:03}.npz';folder=root/'Common135';folder.mkdir(exist_ok=True,parents=True)
    a=combine(parts)
    path=folder/name
    np.savez_compressed(path,**a,channels=np.array(CORE),rate=200,dataset=ds,person=p)
    with np.load(path,allow_pickle=False) as v:
        for k,h in a.items():np.testing.assert_array_equal(v[k],h)
    y=a['y']
    masks=[];signals=[]
    for s in parts:
        y=s.y
        tags=dict(dataset=ds,person=p,session=s.visit,run=s.run,phase=s.phase)
        good=np.isfinite(s.wave).all((1,2))
        seq=''.join(str(int(v)) for v in y)
        masks.append(dict(**tags,rows=s.events,hands=len(y),available=good.sum(),
                   left=((y==0)&good).sum(),right=((y==1)&good).sum(),flagged=int(np.sum(s.flags)) if s.flags is not None else 0,
                   missing_end=s.missing_end,adjacent=max(0,len(y)-1),switch=(np.diff(y)!=0).sum(),pattern=seq))
        for q in s.wave[good]:signals.append((ds,p,sha256(q.astype('<f4',copy=False).tobytes()).hexdigest()))
    receipt=dict(dataset=ds,person=p,file=name,sha256=sha(path),bytes=path.stat().st_size,
                rows=len(a['y']),valid=int(a['valid'].sum()))
    return masks,signals,receipt

def unit(job):
    (ds,p),ref,base,raw,graz,target=job
    match=[]
    if ds=='Graz2a':
        a=bnci(graz,p,'A');b=legacy(ref,'Graz',p,base/'physio128')
        match=crosswalk(a,b)
    elif ds=='Graz2b':a=bnci(graz,p,'B')
    elif ds=='HUST':a=hust(raw,p)
    elif ds=='Farabbi':a=farabbi(raw,p)
    elif ds=='Pan':a=pan(base/'pan',p)
    elif ds=='ZJU':
        from zju_source import zju
        a=zju(raw,p)
    else:a=legacy(ref,ds,p,base/'physio128')
    return *write(ds,p,a,target),match

def summarize(blocks,signals,receipts,match,dest,target):
    keys=['dataset','person','session']
    d=pd.DataFrame(blocks).sort_values(keys+['run'])
    assert not d.duplicated(keys+['run']).any()
    t=d[d.hands>0].copy()
    visit=t.groupby(keys).pattern.sum().rename('sequence').reset_index()
    visit['shared']=visit.groupby(['dataset','sequence']).person.transform('nunique')>1
    visit['repeat']=visit.duplicated(['dataset','person','sequence'],keep=False)
    visit['K']=visit.sequence.str.len()
    v=visit.groupby('dataset')
    g=d.groupby('dataset')
    r=g[['rows','hands','available','left','right','flagged','missing_end','adjacent','switch']].sum()
    r['people']=g.person.nunique();r['visits']=v.session.size()
    r['min_events']=v.K.min();r['max_events']=v.K.max()
    r['switch_rate']=r.switch/r.adjacent
    r['unique_visit_order']=v.sequence.nunique()
    r['reused_across_people']=v.shared.sum()
    r['reused_in_person']=v.repeat.sum()
    hashes=pd.DataFrame(signals,columns=['dataset','person','hash'])
    hashes['duplicate']=hashes.duplicated('hash',keep=False)
    hashes['shared']=hashes.groupby('hash').dataset.transform('nunique')>1
    r[['duplicate_waves','cross_study']]=hashes.groupby('dataset')[['duplicate','shared']].sum()
    dest.mkdir(exist_ok=True,parents=True)
    r.to_csv(dest/'sources.csv')
    print(r.to_string())
    d.groupby(['dataset','phase'])[['rows','hands','available','left','right','flagged','missing_end','adjacent','switch']].sum().to_csv(dest/'phase.csv')
    h=d[d.dataset=='Graz2b']
    if len(h):h.groupby(['session','phase','hands']).person.size().rename('visits').to_csv(dest/'2b.csv')
    if match:
        z=pd.DataFrame(match)
        a=z[['events','wave','labels','flags','deltas','identical']].sum().to_dict()
        a.update(runs=len(z),min_cosine=z.cosine.min(),max_relative=z.relative.max(),median_cosine=z.cosine.median())
        pd.DataFrame([a]).to_csv(dest/'gdf.csv',index=False)
        print(a)
    pd.DataFrame(receipts).sort_values(['dataset','person']).to_csv(target/'Common135'/'receipts.csv',index=False)

def run(base,raw,graz,target,dest,vault,lookup,workers,only=None):
    def locate(key,digest):
        if lookup is None:return vault/key
        if idmap.loc[key,'sha256']!=digest:raise ValueError('Mismatch')
        return vault/idmap.loc[key,'drive_id']
    if lookup:idmap=pd.read_csv(lookup).set_index('original_path')
    index={}
    if only is None or set(only)&(set(LEGACY)|{'Graz2a'}):index=legacy_index(locate)
    ref={(('Graz2a' if k=='Graz' else k),p):v for (k,p),v in index.items()}
    if only is not None and 'ZJU' in only:ref.update({('ZJU',p):None for p in range(1,16)})
    for ds,n in NATIVE.items():
        for p in range(1,n+1):ref.setdefault((ds,p),None)
    todo=[(k,v,base,raw,graz,target) for k,v in ref.items() if only is None or k[0] in only]
    with ProcessPoolExecutor(workers) as ex:outputs=list(ex.map(unit,todo))
    rows=[sum(q,[]) if i!=2 else list(q) for i,q in enumerate(zip(*outputs,strict=True))]
    summarize(*rows,dest,target)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    for name in ['base','raw','graz','target','dest','vault']:arg.add_argument(name,type=Path)
    arg.add_argument('--lookup',type=Path);arg.add_argument('--workers',type=int,default=3)
    arg.add_argument('--only',nargs='+')
    run(**vars(arg.parse_args()))
