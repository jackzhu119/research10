"""WBCIC-SHU blind protocol. Operates only on the seven physical covariance inputs.
No condition labels, stimulus order features, activity metadata or task outcomes.
"""
import sys,json
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np,pandas as pd
from shu_archive import BASE,ROOT,TS,EV,sha,tab,save,table,filekey,SITES
from rest_ready import load_head,heads,subset,measured,score,shift,interpolate,MOTOR
from mi_replay import Replay
from typing_packets import digest as aggregate
from spatial_exchange import donor_batch

OUT=BASE/'s633pred'
SWAP=BASE/'s634swap'
PEOPLE={2:51,3:11}
H=['intact','masked']


def key(g,i,v):return f'C{g}-{i:03d}-{v}'


def keys(g):
    return [key(g,p,v)for p in range(1,PEOPLE[g]+1)for v in range(1,4)]


@lru_cache(300)
def data(k):
    m=json.loads((TS/'meta'/(k+'.json')).read_text())
    f=TS/'signal'/(k+'.npz')
    assert k==m['key']and sha(f)==m['signal']
    with np.load(f)as a:
        assert set(a)=={'task','late','first','second'}
        r=dict(a)
    assert r['first'].shape==r['second'].shape==(20,6,6)
    assert r['task'].shape==r['late'].shape==(m['n'],6,6)
    return r


def read(k):
    with np.load(OUT/(k+'.npz'))as a:return dict(a)


def fixed(d,past=None):
    assert SITES==MOTOR
    head=load_head(7);bank=heads()
    q=d['first'];n=len(d['task'])
    raw=np.concatenate([q,d['second'],d['task'],d['late']])
    assert len(raw)==40+2*n
    uncut=head.raw(raw)
    storage={}
    def add(k,s):
        # q and second only, no task margin enters a shift.
        storage[k+'_first']=s[:,:20].sum(1)/52.
        storage[k+'_second']=s[:,20:40].sum(1)/52.
        storage[k+'_task']=s[:,40:40+n]
        storage[k+'_late']=s[:,40+n:]
    add('intact',uncut.mean(0,keepdims=True))
    state=Replay.prepare(head,q,rest_ready=True)
    if past is not None:previous=Replay.prepare(head,past,rest_ready=True)
    intact=state.activate().scores(d['task']).mean(0)
    np.testing.assert_allclose(intact,storage['intact_task'][0]-storage['intact_first'][0],atol=1e-10)
    mean=uncut[:,:20].mean()-uncut[:,:20].sum(1).mean()/52.
    masked=[];arms={f:[]for f in ('own','refit_paired','spline')}
    if past is not None:arms.update(previous=[],past_shape=[])
    for j,site in enumerate(MOTOR):
        keep=[c for c in MOTOR if c!=site]
        P=subset(MOTOR,keep)
        # All conditionals and task scores downstream use this 5-dimensional input.
        observed=measured(raw,P)
        direct=score(observed,bank[site+'_inverse'],bank[site+'_scale']).mean(0)
        masked.append(direct)
        seen=np.concatenate([observed[:20],observed[40:40+n]])
        current=state.activate(site).scores(seen).mean(0)
        np.testing.assert_allclose(current[:20].mean(),mean,atol=1e-10)
        arms['own'].append(current[20:])
        spline=head.raw(measured(seen,interpolate(j,'spline'))).mean(0)
        for name,g in [('refit_paired',np.r_[direct[:20],direct[40:40+n]]),('spline',spline)]:
            arms[name].append(g[20:]-g[:20].mean()+mean)
        if past is not None:
            old=previous.activate(site).scores(seen).mean(0)
            arms['previous'].append(old[20:])
            arms['past_shape'].append(old[20:]-old[:20].mean()+mean)
    add('masked',np.stack(masked))
    for k,v in arms.items():storage[k]=np.stack(v)
    storage['teacher']=intact
    storage['mean']=float(mean)
    assert all(np.isfinite(v).all()for v in storage.values())
    return storage


def user(job):
    g,i=job
    old=None
    for v in (1,2,3):
        k=key(g,i,v)
        d=data(k)
        f=OUT/(k+'.npz')
        if not f.is_file():save(f,**fixed(d,old))
        old=d['first']
    return g,i


@lru_cache(6)
def bank(g,v):
    refs=np.stack([data(key(g,p,v))['first'].mean(0)for p in range(2,PEOPLE[g]+1)])
    q=np.linalg.inv(refs)
    assert np.linalg.eigvalsh(q).min()>0
    return .5*(q+q.swapaxes(-1,-2))


def swaps(job):
    g,p=job
    errors=[]
    for v in (1,2,3):
        k=key(g,p,v);dest=SWAP/(k+'.npz')
        if dest.exists():
            with np.load(dest)as f:errors.append(f['resid'].item())
            continue
        d=data(k);observed=read(k);head=load_head(7)
        pool=bank(g,v)
        values=[]
        for site in MOTOR:
            P=subset(MOTOR,[x for x in MOTOR if x!=site])
            a=measured(np.concatenate([d['first'],d['task']]),P)
            estimate=np.concatenate([donor_batch(head,pool[j:j+8],site,a,observed['mean'])
                                     for j in range(0,len(pool),8)])
            values.append(estimate)
        pred=np.stack(values,1)
        assert pred.shape==(PEOPLE[g]-1,7,len(d['task'])) and np.isfinite(pred).all()
        residual=float(abs(pred[p-2]-observed['own']).max())
        assert residual<1.e-8
        np.testing.assert_array_equal(pred[p-2]>0,observed['own']>0)
        save(dest,n=len(d['task']),packed=np.packbits(pred>0,axis=-1,bitorder='little'),resid=residual)
        errors.append(residual)
    return g,p,max(errors)


def execute(mode,g,lo,hi,workers):
    with ProcessPoolExecutor(workers)as pool:
        jobs=[(g,i)for i in range(lo,hi+1)if mode=='fixed'or i!=1]
        runner={'fixed':user,'exchange':swaps}[mode]
        for rec in pool.map(runner,jobs):
            print(mode,*rec,flush=True)


def integrity():
    q=table()
    records=[]
    for g in [2,3]:
        meta=[]
        for k in keys(g):
            m=json.loads((TS/'meta'/(k+'.json')).read_text())
            assert m['key']==k and m['signal']==sha(TS/'signal'/(k+'.npz')) and m['truth']==sha(TS/'truth'/(k+'.npz'))
            assert m['events']==sha(EV/(k+'.bdf'))
            meta.append(m)
        d=pd.DataFrame(meta).sort_values(['person','visit'])
        assert len(d)==d.bdf.nunique()==d.signal.nunique()
        # Date differences only. No original dates in released results.
        stamp=pd.to_datetime(d.time,format='%d.%m.%y%H.%M.%S')
        seconds=stamp.groupby(d.person).diff().dropna().dt.total_seconds()
        lag=stamp.dt.normalize().groupby(d.person).diff().dropna().dt.days
        gaps=seconds-d.groupby('person').secs.shift().loc[seconds.index]
        print(g,len(d),lag.min(),lag.max(),int((gaps<=0).sum()),flush=True)
        rec=dict(panel=g,files=len(d),subjects=d.person.nunique(),source_bytes=d.raw_bytes.sum(),
                 signal_bytes=d.retained.sum(),packed=d.compressed_bytes.sum(),same_day=(lag==0).sum(),
                 min_days=lag.min(),max_days=lag.max(),conflicts=(gaps<=0).sum(),clean=d.clean.sum(),
                 complete=d.complete.sum(),hands=d.n.sum(),eligible_pairs=d.ordered.sum())
        records.append(rec)
    tab(633,'integrity',records)


def seal(write=False):
    rows=[]
    for g in [2,3]:
        for name,d in [('markers',EV),('input',TS/'signal'),('truth',TS/'truth'),('ledger',TS/'meta'),('fixed',OUT),('shape',SWAP)]:
            suf={'ledger':'.json','markers':'.bdf'}.get(name,'.npz')
            files=[d/(k+suf)for k in keys(g)if not(name=='shape'and k.split('-')[1]=='001')]
            rows.append(dict(panel=g,view=name,**aggregate(files)))
    if write:
        integrity()
        tab(633,'seal',rows)
    else:assert rows==pd.read_csv(ROOT/'results/S633/seal.csv').to_dict(orient='records')


if __name__=='__main__':
    if sys.argv[1]=='seal':seal(True)
    elif sys.argv[1]=='audit':integrity()
    else:execute(sys.argv[1],*map(int,sys.argv[2:]))
