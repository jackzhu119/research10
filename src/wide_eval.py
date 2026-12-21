"""S140. Same online rule, frozen archived and transferred 14-channel margins."""
import sys,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from order_evidence_eval import score
from stats_common import describe,holm
from cross_site import subject
from wide_source import (legacy,GEOMETRY,DEEP,verify_index,load_models,phy_index,
                         physionet,as_r6,native)
from multisite_source import sha

def compare(engine,models,d,ds,p,ix,ref=None):
    v=[];err=0.
    def forward(m,values):
        v=engine.predict(m,values,ds,f'{p:03}')
        cols=[v['methods'].tolist().index(k) for k in GEOMETRY]
        assert np.array_equal(v['row'],np.arange(len(v['row'])))
        return v['scores'][ix][:,:,cols]
    for j,(m,h) in enumerate(models):
        shadow=forward(m,{**d,'hand':np.full(len(d['hand']),-99)})
        actual=forward(m,d) if ref is None else ref[j,:,:,:len(GEOMETRY)]
        assert np.isfinite(shadow).all() and np.isfinite(actual).all()
        err=max(err,float(np.max(abs(actual-shadow))))
        if ref is None:np.testing.assert_array_equal(actual,shadow)
        else:np.testing.assert_allclose(actual,shadow,atol=1.e-6,rtol=1.e-6)
        v.append(actual)
    return (np.stack(v) if ref is None else ref),err

def unit(job):
    root,record,base,target=job
    engine,features,models,refs=_runner
    ds=record.dataset;p=record.person
    v=subject(root,record)
    if ds=='PhysioNet':
        a,ix,known=physionet(refs[p],p,v,models)
        names=GEOMETRY+DEEP;err=0.
    else:
        c,err=native(ds,p,v,base,features)
        a=as_r6(v,ds,p,c);ix=np.arange(len(c))
        known=None;names=GEOMETRY
    allv,e=compare(engine,models,a,ds,p,ix,known)
    assert allv.shape==(5,len(ix),4,len(names)) and np.isfinite(allv).all()
    out=[]
    for fold,x in enumerate(allv):
        for j,method in enumerate(names):
            out.extend([dict(head=method,fold=fold+1,**t) for t in score(ds,p,v,x[:,-1,j])])
    payload={k:v[k] for k in ('y','run','visit','event','phase','index','flag')}
    if known is None:payload['cov']=a['cov']
    dst=target/f'{ds}-{p:03}.npz'
    np.savez_compressed(dst,**payload,scores=allv,heads=np.array(names))
    with np.load(dst,allow_pickle=False) as h:np.testing.assert_array_equal(h['scores'],allv)
    r=dict(dataset=ds,person=p,trials=len(ix),max_cov_delta=err,mask_delta=e,folds=len(models),
           methods=len(names),file=dst.name,sha256=sha(dst),bytes=dst.stat().st_size)
    return out,r

def summarize(q,receipt,dest):
    dest.mkdir(exist_ok=True,parents=True)
    g=receipt.groupby('dataset')
    r=g[['trials','folds']].sum()
    r['people']=g.person.size();r['methods']=g.methods.min();r['max_cov_delta']=g.max_cov_delta.max();r['max_mask_delta']=g.mask_delta.max()
    r.to_csv(dest/'audit.csv')
    keys=['dataset','head','scope','method']
    z=q.groupby(keys+['person'])
    assert z.fold.nunique().eq(5).all()
    assert z.events.nunique().eq(1).all()
    a=z[['ba','accuracy','events','right_pct']].mean().reset_index()
    g=a.groupby(keys)
    s=g[['ba','accuracy','right_pct']].mean()
    s['defined']=g.ba.count();s['people']=g.person.nunique();s['events']=g.events.sum()
    s.to_csv(dest/'scores.csv')
    effects=[]
    for (ds,head,scope),v in a.groupby(keys[:3]):
        u=v.pivot(index='person',columns='method',values='ba')
        name='pair' if scope=='all' else 'difference'
        for ref in sorted(set(u)-{name}):
            primary=(ds in ['ZJU','PhysioNet'] and head=='ea_mdm' and scope in ['all','second'] and ref=='single')
            effects.append(dict(dataset=ds,head=head,scope=scope,reference=ref,primary=primary,
                                **describe((u[name]-u[ref]).dropna())))
    b=pd.DataFrame(effects)
    assert b.primary.sum()==4
    b.loc[b.primary,'holm']=holm(b.loc[b.primary,'p'])
    b.to_csv(dest/'effects.csv',index=False)
    print(r.to_string());print(s.xs('second',level='scope').ba.unstack().round(3).to_string())
    print(b[b.primary][['dataset','scope','n','estimate','lo','hi','positive','negative','holm','sign_p']].round(7).to_string(index=False))

def run(base,vault,lookup,target,dest,roots,workers=4):
    index=verify_index(vault,lookup)
    models=load_models(index);refs=phy_index(index)
    target.mkdir(exist_ok=True,parents=True)
    tasks=[]
    for root in roots:
        for r in pd.read_csv(root/'receipts.csv').itertuples(index=False):
            if r.dataset in ('ZJU','PhysioNet','Pan','HUST'):
                from types import SimpleNamespace
                tasks.append((root,SimpleNamespace(**r._asdict()),base,target))
    assert len(tasks)==143
    global _runner
    with legacy(index) as (engine,features):
        _runner=engine,features,models,refs
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as ex:
            reports=list(ex.map(unit,tasks))
    rows=pd.DataFrame([v for block,_ in reports for v in block])
    r=pd.DataFrame([v for _,v in reports]);r.to_csv(target/'receipts.csv',index=False)
    summarize(rows,r,dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:6]),list(map(Path,sys.argv[6:])))
