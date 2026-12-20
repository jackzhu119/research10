"""S94. Audit every marked electrode belonging to the central spatial filter."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys,tempfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from public_files import rows,download
from stieger_eeg import digest
from compact import position
SITES='C3 C1 C5 FC3 CP3 C4 C2 C6 FC4 CP4'.split()
CONFLICTS={(35,7),(15,2)}
def selection(base):
    out=[]
    for (p,v),item in sorted(rows().items()):
        c='compact' if v<=4 else 'central'
        f=base/c/f'V{v:02d}/S{p:02d}.npz'
        meta=json.loads(f.with_suffix('.json').read_text())
        assert meta['publisher_md5']==item['md5']
        assert (meta['derivatives']['compact'] if v<=4 else meta['sha256_cache'])==digest(f)
        with np.load(f) as z:
            marked=z['labels'][z['raw_noisy']].tolist()
            names=[k for k in SITES if k in marked]
            assert bool(names)==z['noisy'][:2].any()
        out.append(dict(person=p,visit=v,source=item['name'],marked=len(marked),
                     central=len(names),electrodes='|'.join(names),sha256=meta['sha256_original']))
    t=pd.DataFrame(out)
    assert len(t)==598 and (t.central>0).sum()==14
    return t

def load(folder,r):
    dest=folder/Path(r['source']).with_suffix('.npz').name
    receipt=json.loads(dest.with_suffix('.json').read_text())
    assert receipt['sha256']==r['sha256'] and digest(dest)==receipt['derivative']
    with np.load(dest) as z:return z['data'],z['keys'],z['flag']

def original(base,folder,r,tmp):
    p,v=r['person'],r['visit']
    item=rows()[p,v]
    download_to=folder/'original' if (p,v) in CONFLICTS else tmp
    f,h=download(download_to,item)
    assert h==r['sha256']
    d=loadmat(f,variable_names=['BCI'],squeeze_me=True,struct_as_record=False)['BCI']
    assert d.SRATE==1000
    labels=[str(x).upper() for x in d.chaninfo.label]
    assert len(set(labels))==62
    bad=[labels[int(q)-1] for q in np.atleast_1d(d.chaninfo.noisechan).ravel()]
    flag=np.isin(SITES,bad)
    assert r['electrodes']=='|'.join(np.array(SITES)[flag])
    k=np.array([[i,int(y.tasknumber),int(y.runnumber),int(y.trialnumber),int(y.targetnumber),
        0 if np.isnan(y.targethitnumber) else int(y.targethitnumber),int(y.resultind)-4001,int(y.artifact)]
        for i,y in enumerate(d.TrialData)])
    with np.load(base/f'knots/V{v:02d}/S{p:02d}.npz') as z:
        np.testing.assert_array_equal(k,z['keys'])
        np.testing.assert_array_equal(position(d,k),z['points'])
    select=np.array([labels.index(a) for a in SITES])
    source=np.concatenate([x[select,3880:4000+length] for x,length in zip(d.data,k[:,6],strict=True)],axis=1)
    assert source.shape==(10,k[:,6].sum()+len(k)*120) and np.isfinite(source).all()
    dest=folder/Path(r['source']).with_suffix('.npz').name
    stage=dest.with_suffix('.tmp')
    with stage.open('wb') as f:np.savez(f,data=source,keys=k,flag=flag)
    with np.load(stage) as q:np.testing.assert_array_equal(q['data'],source)
    stage.replace(dest)
    rec=dict(r,bytes=item['size'],samples=source.shape[1],type=str(source.dtype),derivative=digest(dest))
    stage.write_text(json.dumps(rec,indent=1)+'\n')
    stage.replace(dest.with_suffix('.json'))
def unit(job):
    base,folder,r=job
    dest=folder/Path(r['source']).with_suffix('.npz').name
    if not dest.exists() or not dest.with_suffix('.json').exists():
        with tempfile.TemporaryDirectory(dir=folder) as t:
            original(base,folder,r,Path(t))
    load(folder,r)
    rec=json.loads(dest.with_suffix('.json').read_text());rec.pop('derivative')
    print(r['source'],r['electrodes'],rec['bytes'],rec['type'],flush=True)
    return rec
def run(base,folder,dest,j):
    folder.mkdir(exist_ok=True,parents=True,mode=0o700)
    t=selection(base)
    a=t[t.central>0]
    with ProcessPoolExecutor(max_workers=j) as pool:
        out=list(pool.map(unit,[(base,folder,r) for r in a.to_dict('records')]))
    dest.mkdir(exist_ok=True,parents=True)
    t.to_csv(dest/'selection.csv',index=False)
    q=pd.DataFrame(out);q.to_csv(dest/'members.csv',index=False)
    print('files',len(q),'bytes',q.bytes.sum(),'samples',q.samples.sum())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
