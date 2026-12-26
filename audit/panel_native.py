"""BNCI triggers and physical candidate sets. Fixed partitions, no adaptive cuts."""
import sys
from pathlib import Path
from dataclasses import dataclass
from itertools import combinations,product
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd
import scipy.io
from panel_bnci import sha,ROOT,GROUPS

@dataclass(frozen=True)
class Run:
    cohort:str
    tag:str
    person:int
    run:int
    codes:np.ndarray
    target:np.ndarray
    channels:list
    X:np.ndarray
    trial:object
    rep:int
    fs:int=256

def catalog(base):
    tabs=[]
    for k in GROUPS:
        d=next(base.glob('panel-'+k+'-*'))
        m=pd.read_csv(d/'manifest.csv')
        assert (m.cohort==k).all()
        for r in m.itertuples():
            f=d/r.name
            assert sha(f)==r.sha256 and f.stat().st_size==r.bytes
        tabs.append(m)
    t=pd.concat(tabs)
    assert len(t)==t.sha256.nunique()==38
    return t

def runs(base):
    for r in catalog(base).itertuples():
        k=r.cohort
        f=next(base.glob('panel-'+k+'-*'))/r.name
        o=scipy.io.loadmat(f,simplify_cells=True)
        if k=='003-2015':
            name=f.stem
            for j,stage in enumerate(('train','test')):
                a=o[name][stage]
                assert a.shape[0]==11
                physical=a[9]
                assert np.all(physical==physical.astype(int))
                n=int(physical.max())
                assert n in (12,36)
                if not set(np.unique(a[10]))=={0,1}:raise ValueError('target channel')
                yield Run(k,'char'if n==36 else 'guger',int(name[1:]),j,physical.astype(int),
                     (a[10]==1),'Fz Cz P3 Pz P4 PO7 Oz PO8'.split(),a[1:9].T,None,15)
        else:
            v=o['data'];als=k=='008-2014'
            if not als:assert isinstance(v,list)and len(v)==3
            for j,u in enumerate([v]if als else v):
                assert int(u.get('fs',256))==256
                assert list(u['classes'])==['NonTarget','Target']
                assert len(u['classes_stim'])==12
                tag='als'if als else {'S':'matrix','G':'geo'}[f.stem[-1]]
                yield Run(k,tag,int(f.stem[1:3]),j,u['y_stim'].astype(int),u['y']==2,
                    list(u['channels']),u['X'],u['trial'].astype(int)-1,10 if als else 8)

def segment(physical,native,rep):
    ix=np.flatnonzero(physical)
    ticks=ix[np.r_[True,(np.diff(ix)>1)|(np.diff(physical[ix])!=0)]]
    K=physical.max()
    t=ticks.reshape(-1,rep*K)
    ids=physical[t]-1
    assert np.all(np.sort(ids.reshape(-1,K))==np.arange(K))
    if native is not None:np.testing.assert_array_equal(t[:,0],native)
    assert np.diff(t,axis=1).max()<np.min(t[1:,0]-t[:-1,-1])
    return t,ids

@lru_cache(None)
def hypotheses(K,mode):
    if K==36:return np.arange(36)[:,None]
    if K!=12:raise ValueError('code size')
    return np.array(list(product(range(6),range(6,12)))if mode=='axis'else list(combinations(range(12),2)))
def masks(ids,K,mode='axis'):
    a=hypotheses(K,mode)
    return np.any(ids[:,None,None]==a[None,:,:],axis=-1)
def gaps(B,t,K):
    # Count gaps after physical design and candidate set have been fixed.
    # Uniform support, no assisted training with the actual chosen pair.
    n=B.sum(0)
    assert n.min()==n.max() and n.min()>1
    bins=np.nonzero(B.T)[1].reshape(B.shape[1],-1)
    v=np.diff(bins,axis=1)
    same=np.diff(bins//K,axis=1)==0
    dt=np.diff(t[bins],axis=1)
    return {'cycles':np.where(same,v,1000).min(1)>=2,'trial':v.min(1)>=2,
        '500ms':dt.min(1)>=128,'steps3':v.min(1)>=3,'any':np.ones(len(n),bool)},v,dt

def direct(digest):
    return hashlib.sha256(np.asarray(digest,dtype='<i4').tobytes()).hexdigest()

def extract(base):
    records=[];a=[];cycles=[]
    for r in runs(base):
        t,c=segment(r.codes,r.trial,r.rep)
        K=int(r.codes.max())
        for idx,(clock,ids)in enumerate(zip(t,c,strict=True)):
            token=dict(tag=r.tag,person=r.person,run=r.run,trial=idx)
            cy=ids.reshape(-1,K)
            for j,row in enumerate(cy):cycles.append(dict(**token,cycle=j,order=direct(row)))
            b=masks(ids,K)
            assert np.all(b.sum(0)==r.rep*(1 if K==36 else 2))
            table={}
            for name in ['axis','unstructured']if K==12 else ['axis']:
                B=masks(ids,K,name);table[name]=(B,*gaps(B,clock,K))
            # Target channel is joined after computing physical alternatives.
            y=r.target[clock]
            hit=int(np.flatnonzero((b==y[:,None]).all(0)).item())
            for name,(B,choices,v,dt)in table.items():
                m=np.flatnonzero((B==y[:,None]).all(0)).item()
                for rule,s in choices.items():
                    count=int(s.sum())
                    a.append(dict(**token,candidates=B.shape[1],mode=name,rule=rule,count=count,
                        unique=int(count==1),empty=int(count==0),retained=int(s[m]),
                        hit=s[m]/count if count else 1/len(s),
                        bits=np.log2(count)if count else np.nan,shortest=np.min(v[m]),
                        min_ms=np.min(dt[m])*1000/r.fs,adjacent=(v[m]==1).sum()))
            records.append(dict(**token,sequence=direct(ids),target=int(hit),labels=direct(y),
                spacing=direct(np.diff(clock)),steps=len(ids),K=K,cycles=len(cy),min_isi=np.diff(clock).min(),
                max_isi=np.diff(clock).max(),first=clock[0],tail=len(r.codes)-1-clock[-1]))
    return pd.DataFrame(records),pd.DataFrame(a),pd.DataFrame(cycles)
def reuse(d):
    # Compare to prior records from other people only, plus same-index rosters.
    rows=[]
    for tag,t in d.groupby('tag'):
        for r in t.itertuples():
            prev=t[t.person!=r.person]
            alt=d[(d.tag.isin(['geo','matrix']))&(d.tag!=tag)&(d.person==r.person)]if tag in ('geo','matrix') else t.iloc[:0]
            for code,lib in [('across',prev),('cross_interface',alt)]:
                if not len(lib):continue
                for condition,w in [('prior',lib),('position',lib[(lib.run==r.run)&(lib.trial==r.trial)]),
                    ('script',lib[lib.sequence==r.sequence]),('durations',lib[lib.spacing==r.spacing])]:
                    n=w.target.value_counts()
                    a=n.index[n==n.max()]
                    rows.append(dict(tag=tag,person=r.person,unit=code,rule=condition,
                        covered=int(len(n)>0),hits=sum(w.target==r.target),
                        correct=int(r.target in a)/len(a)if len(a)else 1/36,
                        pure=int(len(n)==1),support=len(n)))
    return pd.DataFrame(rows)
def report(base):
    out=ROOT/'results/S293'
    store=base/'s293a';store.mkdir(exist_ok=True)
    d,t,c=extract(base)
    r=reuse(d)
    for code,w in [('trials',d),('support',t),('cycles',c),('reuse',r)]:
        w.to_csv(store/(code+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    u=d.groupby('tag').agg(n=('person','nunique'),trials=('sequence','size'),flashes=('steps','sum'),
          full_scripts=('sequence','nunique'),answer_sets=('target','nunique'),target_paths=('labels','nunique'),
          delay_sets=('spacing','nunique'),cycles=('cycles','sum'),min_isi=('min_isi','min'),max_isi=('max_isi','max'),
          first=('first','min'),tail=('tail','min')).join(c.groupby('tag').order.nunique().rename('unique_cycles'))
    u.to_csv(out/'units.csv');print(u.to_string(),flush=True)
    w=t.groupby(['tag','mode','rule']).agg(records=('hit','size'),empty=('empty','sum'),unique=('unique','sum'),
        retained=('retained','sum'),hit=('hit','mean'),min_count=('count','min'),alternatives=('count','mean'),
        max_count=('count','max'),bits=('bits','mean'),min_steps=('shortest','min'),min_ms=('min_ms','min'),adjacent=('adjacent','sum'))
    w.to_csv(out/'support.csv')
    print(w.reset_index().query("mode=='axis' and rule in ['steps3','trial','500ms']").drop(columns=['mode','min_count','max_count']).round(4).to_string(index=False))
    g=r.groupby(['tag','unit','rule']).agg(n=('correct','size'),coverage=('covered','sum'),pure=('pure','sum'),accuracy=('correct','mean'))
    g.to_csv(out/'reuse.csv')
    print(g.reset_index().query("rule in ['position','script']").round(5).to_string(index=False))
    sources=catalog(base)
    sources.groupby('cohort').agg(files=('sha256','size'),bytes=('bytes','sum')).assign(
        sha256_list=sources.groupby('cohort').sha256.apply(lambda s:hashlib.sha256(''.join(s).encode()).hexdigest())).to_csv(out/'sources.csv')
    # Third-party descriptions and public loader versions are source metadata.
    folder=base/'research/s293sources'
    rows=[dict(url=f.read_text(),source_sha=sha(f.with_suffix('')))for f in sorted(folder.glob('*.url'))]
    pd.DataFrame(rows).to_csv(ROOT/'catalog/bnci_readings.csv',index=False)
if __name__=='__main__':report(Path(sys.argv[1]))
