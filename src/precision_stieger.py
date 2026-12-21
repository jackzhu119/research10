"""S118. Direct original-signal comparison under S96 and all-carry priors."""
import numpy as np
import pandas as pd
import sys,tempfile,json,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from direct_stieger import ledger,repairs,sha,read,binding64
from public_files import rows,download
from repr_blocks import stieger
from physical_replay import replay
from exit_balance import paths
from memory_boundary import law
from contact_fast import native
from path_decode import bank
from clock_code import infer
from reset_path import history
from clock_exit import Epochs

def pos(x,mu,sd):
    pred=2047.5+54.6*(x-mu)/sd
    return np.floor(np.clip(pred,.05*4095.,.95*4095.))

def integer(z):
    return abs(z-np.rint(z))<1.e-6

def first_error(a,y):
    return abs(a-y)>1.e-6

def select(job):
    base,correction,p=job
    out=[];cases=[]
    for b in stieger(base,p,correction):
        rep,rule=law(b);a=b.project(rep)
        y=np.array([z[1] for z in paths(base,b,True)])+2047.5
        x=np.array([z[0] for z in a.x])
        assert np.isfinite(y).all()
        ix,slot,supported,pred,_,models,index=bank(a,rule)
        chosen=infer(pred[:,:,1],a.n[ix],supported)[0]
        trial=np.arange(len(ix))
        tags=dict(person=p,visit=b.visit,group=b.group,axis=b.axis)
        prior=pos(x,models[0].mu,models[0].sd)
        z=slice(2*b.dim+1,2*b.dim+9)
        wrong=(first_error(prior[z],y[z])&integer(y[z])).sum()
        if wrong:cases.append(dict(**tags,integer_misses=wrong))
        raw_pred=np.array([pos(x[ix],r.mu[ix],r.sd[ix]) for r in models])
        for label,c in [('carry',np.zeros(len(ix),int)),('prefix',chosen[:-1]),('full',np.full(len(ix),chosen[-1]))]:
            a0=raw_pred[index[trial,c],trial]
            assert np.isfinite(a0).all()
            for run in (2,3):
                r=a.run[ix]==run
                v=y[ix[r]];estimate=a0[r];valid=integer(v)
                diff=abs(estimate-np.rint(v))
                out.append(dict(**tags,run=run,rule=label,events=r.sum(),coordinates=v.size,
                   eligible=valid.sum(),excluded=(~valid).sum(),exact=((diff==0)&valid).sum(),
                   large=((diff>1)&valid).sum(),absolute=diff[valid].sum(),worst=diff[valid].max(initial=0.)))
    return cases,out

def sampling(base,correction,dest,workers):
    native()
    with ProcessPoolExecutor(workers) as pool:
        ans=list(pool.map(select,[(base,correction,p) for p in range(1,63)]))
    c=pd.DataFrame([x for a,_ in ans for x in a])
    t=pd.DataFrame([x for _,b in ans for x in b])
    assert c.integer_misses.sum()==37
    reset=t.groupby(['axis','run','rule']).agg(events=('events','sum'),coordinates=('coordinates','sum'),
          eligible=('eligible','sum'),excluded=('excluded','sum'),exact=('exact','sum'),large=('large','sum'),
          absolute=('absolute','sum'),worst=('worst','max')).reset_index()
    dest.mkdir(exist_ok=True,parents=True)
    reset.to_csv(dest/'boundaries.csv',index=False)
    target=c.groupby(['person','visit']).integer_misses.sum().to_dict()
    panel=[]
    for k,r in rows().items():
        m=ledger()[r['name']]
        q='target' if k in target else 'repair' if m['sha256'] in repairs() else 'candidate'
        panel.append(dict(person=k[0],visit=k[1],source=r['name'],bytes=r['size'],sha256=m['sha256'],sample=q,misses=target.get(k,0)))
    items=pd.DataFrame(panel)
    for _,z in items[items['sample']=='candidate'].groupby('person'):
        i=z.source.apply(lambda name:hashlib.sha256(('S118|'+name).encode('ascii')).hexdigest()).sort_values().index[0]
        items.loc[i,'sample']='control'
    items=items[items['sample']!='candidate']
    assert items[items['sample']=='control'].person.nunique()==62 and set(repairs())<=set(items.sha256)
    items.to_csv(dest/'sample.csv',index=False)
    print(items.groupby('sample').agg(records=('source','size'),people=('person','nunique'),raw_bytes=('bytes','sum'),misses=('misses','sum')))
    print(reset.groupby(['run','rule'])[['eligible','exact','large','absolute']].sum())

def acquire(job):
    meta,raw,cache,tmp=job
    name=meta['name']
    q=cache/Path(name).with_suffix('.npz');f=q.with_suffix('.json')
    if q.exists() and f.exists():
        rec=json.loads(f.read_text())
        assert rec['sha256']==ledger()[name]['sha256'] and rec['derived']==sha(q)
        return rec
    with tempfile.TemporaryDirectory(dir=tmp) as work:
        folder=raw if (raw/name).is_file() else Path(work)
        source,h=download(folder,meta)
        if h!=ledger()[name]['sha256']:raise ValueError('Unexpected publisher SHA-256')
        arrays,info=read(source)
        stage=q.with_suffix('.temp')
        with stage.open('wb') as h:np.savez_compressed(h,**arrays)
        with np.load(stage) as z:
            for key,val in arrays.items():np.testing.assert_array_equal(z[key],val)
        stage.replace(q)
        rec=dict(**info,derived=sha(q))
        stage.write_text(json.dumps(rec,indent=1)+'\n');stage.replace(f)
    return rec

def originals(table,raw,cache,tmp,workers,dest):
    rr=rows()
    binding64()
    cache.mkdir(exist_ok=True,parents=True)
    tasks=[(rr[r.person,r.visit],raw,cache,tmp) for r in table.itertuples()]
    start=time.monotonic();out=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,rec in enumerate(pool.map(acquire,tasks),1):
            out.append(rec)
            if j%10==0 or j==len(tasks):print('verified',j,'of',len(tasks),round(time.monotonic()-start),flush=True)
    source=pd.DataFrame(out).drop(columns='derived')
    assert len(source)==len(table)
    source.to_csv(dest/'originals.csv',index=False)
    print(source.agg({'trial_count':'sum','updates':'sum','bytes':'sum','witnesses':'sum','max_relative':'max'}))

def contrast(job):
    base,correction,cache,p,meta=job
    output=[];prior=None
    for b in stieger(base,p,correction):
        if b.visit not in meta:continue
        name,sample=meta[b.visit]
        if b.visit!=prior:
            f=cache/Path(name).with_suffix('.npz')
            r=json.loads(f.with_suffix('.json').read_text())
            assert r['sha256']==ledger()[name]['sha256'] and r['derived']==sha(f)
            with np.load(f) as v:
                k=v['keys'];first=v['first'];amp=np.split(v['amp'],(k[:,6]//40).cumsum()[:-1])
            prior=b.visit
        task=['LR','UD','2D'].index(b.axis)+1
        groups=np.split(np.unique(k[k[:,1]==task,2]),2)[b.group-1]
        ix=np.flatnonzero(np.isin(k[:,2],groups))
        keep=ix[b.run==1]
        np.testing.assert_array_equal(k[ix,6],b.n*40)
        np.testing.assert_array_equal(k[ix,4]-(2 if task==2 else 0),b.command)
        y=first[keep][:,[0,1] if task==3 else [task-1]]
        truth=np.array([q[1] for q in paths(base,b,True)])[b.run==1]+2047.5
        np.testing.assert_allclose(y,truth,rtol=0,atol=1e-8)
        rep,rule=law(b)
        old=b.project(rep)
        aa=[amp[i]@b.weights().T for i in ix]
        direct=Epochs(old.run,old.command,old.n,aa,0,b.dim,151)
        valid=integer(y);observed=np.column_stack([b.actual[b.run==1],b.n[b.run==1]])
        rows=[]
        for a in [old,direct]:
            h=history(a,rule,1)
            j=np.flatnonzero(a.run==1)
            raw=np.array([a.x[i][0] for i in j])
            screen=pos(raw,h.mu[j],h.sd[j])
            hit=(h.predict(j)==observed).all(1)
            correct=(~first_error(screen,y))
            rows.append((correct,hit))
        (ac,ah),(bc,bh)=rows
        mask=np.zeros(len(y),bool);mask[2*b.dim+1:2*b.dim+9]=True
        original=mask[:,None]&valid
        diff=abs(np.concatenate(aa)-np.concatenate(old.x))
        output.append(dict(person=p,source=name,sample=sample,axis=b.axis,group=b.group,
            events=len(y),coordinates=y.size,integer=valid.sum(),checked=original.sum(),
            orig_old_miss=(original&~ac).sum(),orig_new_miss=(original&~bc).sum(),
            old_miss=(valid&~ac).sum(),new_miss=(valid&~bc).sum(),motion_fix=(bc&~ac).sum(),
            motion_loss=(ac&~bc).sum(),old_joint=ah.sum(),new_joint=bh.sum(),joint_fix=(bh&~ah).sum(),
            joint_loss=(ah&~bh).sum(),values=diff.size,projection_abs=diff.sum(),max_delta=diff.max()))
    return output

def compare(base,correction,cache,table,dest,workers):
    native()
    j=[(base,correction,cache,p,{r.visit:(r.source,r.sample) for r in a.itertuples()}) for p,a in table.groupby('person')]
    with ProcessPoolExecutor(workers) as pool:
        t=pd.DataFrame([x for part in pool.map(contrast,j) for x in part])
    assert len(t)==6*len(table)
    fields=list(t.columns[5:])
    summary=t.groupby(['sample','axis']).agg({k:'max' if k=='max_delta' else 'sum' for k in fields})
    summary.to_csv(dest/'precision.csv')
    print(t.groupby('sample')[['events','integer','orig_old_miss','orig_new_miss','old_miss','new_miss','motion_fix','motion_loss','joint_fix','joint_loss']].sum().to_string())
    assert t.orig_old_miss.sum()==table.misses.sum()

if __name__=='__main__':
    base,correction,raw,cache,tmp,dest=map(Path,sys.argv[1:7]);workers=int(sys.argv[7])
    if not (dest/'sample.csv').exists():sampling(base,correction,dest,workers)
    source=pd.read_csv(dest/'sample.csv')
    originals(source,raw,cache,tmp,workers,dest)
    compare(base,correction,cache,source,dest,workers)
