"""S143. PhysioNet EEGMMIDB movement. Compare a fresh imagery reconstruction to R6."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,sys,zipfile,json,os
from hashlib import sha256
import numpy as np
import pandas as pd
from physio_clock import edf
from wide_source import verify_index,phy_index,legacy,load_models,GEOMETRY,covariance,unpack,filtering
from wide_eval import compare
from multisite_source import ROOT,WIDE,columns,sha,Section
from multisite_prepare import write
from order_evidence import features,Margin
from yang_eval import MODEL
from local_balance import diagnose

def verify(base,ledger):
    h=(ROOT/'results/S129/archive.sha256').read_text().split()[0]
    if sha(base)!=h:raise ValueError('Changed source ZIP')
    f=ledger/'features.csv'
    if sha(f)!=json.loads((ROOT/'results/S128/fingerprint.json').read_text())['fingerprint']:raise ValueError('Ledger')
    a=pd.read_csv(f)
    assert a.source.is_unique and len(a)==654
    return a.set_index('source')

def capture(archive,ledger,p,num,root):
    tag=f'S{p:03}R{num:02}';name=tag+'.edf'
    f=zipfile.Path(archive,f'files/S{p:03}/{name}')
    entry=ledger.loc[name]
    if sha256(f.read_bytes()).hexdigest()!=entry.original:raise ValueError('EDF')
    x,names,c,qc=edf(f)
    g=root/(tag+'.npz')
    if sha(g)!=entry.features:raise ValueError('S128 digest')
    with np.load(g,allow_pickle=False) as u:
        for k in ['code','start','onset','duration','fs']:np.testing.assert_array_equal(getattr(c,k),u[k])
    raw=x[columns(names,WIDE)]
    end=np.minimum(c.start+c.n,np.r_[c.start[1:],x.shape[-1]])
    start=c.start;fs=c.fs
    ok=start[:,None]+np.rint(np.arange(1.,3.,.5)*fs).astype(int)<=end[:,None]
    more=max(0,int(start[-1]+2.5*fs-x.shape[-1]))
    # Causal filter padding exists only beyond the source length. Drop all affected windows.
    z=covariance(np.pad(raw,((0,0),(0,more))),fs,start)
    z[~ok.repeat(4,axis=1)]=np.nan
    sel=c.code>0
    assert ok[sel].all()
    # Match the preregistered legacy 200 Hz zero-order hold, not future interpolation.
    broad=filtering(x[columns(names)],fs,(1.,40.))
    idx=start[sel,None]+np.arange(500)*fs//200
    assert (idx[:,-1]<end[sel]).all()
    wave=broad[:,idx].transpose(1,0,2).astype('f4')
    task='execution' if num%2 else 'imagery'
    a=Section(1,num,c.code[sel]-1,wave,start[sel],task,None,len(c.code))
    return a,z,c

def whole(z,ledger,p,nums,root):
    pieces=[];keys={}
    def append(k,v):keys.setdefault(k,[]).append(v)
    for num in nums:
        section,cov,clock=capture(z,ledger,p,num,root);pieces.append(section)
        n=len(cov)
        append('hand',clock.code-1);append('cov',cov);append('run',np.repeat(num,n))
        append('onset_sample',clock.start);append('trial',np.arange(n))
        append('task',np.where(clock.code>0,('ME' if num%2 else 'MI'),'REST'))
        append('trial_id',np.array([f'S{p:03}-{num:02}-{i:03}' for i in range(n)]))
        append('session',np.ones(n,int))
    data={k:np.concatenate(v) for k,v in keys.items()}
    return pieces,data

def same(a,b):
    for k in ['hand','onset_sample','trial','run','task','session']:
        np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_allclose(a['cov'],b['cov'],atol=1.e-7,rtol=1.e-6,equal_nan=True)
    x,y=a['cov'],b['cov']
    return dict(max_cov_delta=float(np.nanmax(abs(x-y))),matrices=np.isfinite(x[:,:,0,0]).sum(),
                exact_matrices=np.all(x==y,axis=(2,3)).sum(),rest=(a['hand']==-1).sum(),active=(a['hand']>=0).sum())

def unit(p):
    source,ledger,base,refs,engine,models,core,target=global_state
    with zipfile.ZipFile(source) as z:
        parts,d=whole(z,ledger,p,[4,8,12],base/'physio128')
        other,v=whole(z,ledger,p,[3,7,11],base/'physio128')
    with zipfile.ZipFile(refs[p]['cov']) as z:
        orig=unpack(z.read(f'cache/PhysioNet/S{p:03}.npz'))
    quality=same(d,orig)
    with np.load(base/'inputs'/'Common135'/f'PhysioNet-{p:03}.npz') as u:
        for k,h in [('wave','wave'),('y','y'),('event','order')]:
            reconstructed=np.concatenate([getattr(part,h) for part in parts])
            if k=='wave':
                quality['core_error']=np.abs(reconstructed-u[k]).max()
                np.testing.assert_allclose(reconstructed,u[k],atol=1.e-5,rtol=1.e-5)
            else:np.testing.assert_array_equal(reconstructed,u[k])
    if target is None:return quality
    ds='Execution'
    _,hashes,receipt=write(ds,p,other,target)
    ix=np.flatnonzero(v['hand']>=0)
    rec=dict(person=p,**quality,me=len(ix),all_me=len(v['hand']))
    results,e=compare(engine,models,v,ds,p,ix)
    rec.update(label_error=e)
    payload=dict(y=v['hand'][ix],run=v['run'][ix],visit=v['session'][ix],
          event=v['onset_sample'][ix],phase=v['task'][ix],index=np.arange(len(ix)),flag=np.zeros(len(ix),bool))
    f=target/'Wide140'/receipt['file']
    np.savez_compressed(f,**payload,scores=results,heads=np.array(GEOMETRY),cov=v['cov'][ix])
    f2=target/'Order139'/receipt['file']
    x,count=features(np.concatenate([section.wave for section in other]))
    rec.update(missing=count.sum())
    np.savez_compressed(f2,**payload,x=x,score=core.predict(x))
    marks=[]
    for file in [f,f2]:
        marks.append(dict(dataset=ds,person=p,file=file.name,sha256=sha(file),bytes=file.stat().st_size))
    return rec,receipt,*marks,[h[2] for h in hashes]

def run(source,base,vault,lookup,dest,target=None,workers=3):
    global global_state
    ledger=verify(source,base/'physio128')
    rows=[]
    for ref,r in ledger.iterrows():
        file=base/'physio128'/(ref.split('.')[0]+'.npz')
        assert sha(file)==r.features
        with np.load(file) as z:y=z['code'][z['code']>0]-1
        rows.append(dict(task='ME' if int(ref[5:7])%2 else 'MI',**diagnose(y)))
    pd.DataFrame(rows).groupby('task').sum().to_csv(dest/'schedule.csv')
    files=verify_index(vault,lookup);refs=phy_index(files)
    with legacy(files) as (engine,feature):
        core_path=base/'inputs/Order139/model.npz'
        assert sha(core_path)==MODEL
        with np.load(core_path) as z:core=Margin(*z['external'])
        if target:
            for k in ['Common135','Wide140','Order139']:(target/k).mkdir(exist_ok=True,parents=True)
        global_state=(source,ledger,base,refs,engine,load_models(files),core,target)
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as ex:
            result=list(ex.map(unit,range(1,110)))
    if not target:
        frame=pd.DataFrame(result)
    else:
        rows,*other,hashes=zip(*result)
        frame=pd.DataFrame(rows);hashes=sum(hashes,[])
        assert len(set(hashes))==len(hashes)
        for k,t in zip(['Common135','Wide140','Order139'],other):
            pd.DataFrame(t).to_csv(target/k/'receipts.csv',index=False)
    maxima=['max_cov_delta','core_error']+(['label_error'] if target else [])
    a=frame.drop(columns=['person'],errors='ignore').sum().to_dict()
    for k in maxima:a[k]=frame[k].max()
    a['people']=len(frame)
    print(a)
    pd.DataFrame([a]).to_csv(dest/('transfer.csv' if target else 'reconstruction.csv'),index=False)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
