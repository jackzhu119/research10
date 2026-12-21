"""S107. Quantization of the Laplacian before detrending. A: archived, B: recentered, C: double."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,os,json,zipfile,hashlib
import numpy as np
import pandas as pd
from forenzo_source import RecoverableRangeFile
from forenzo_verify import digest,raw_signals,ROOT
from native_signal import amplitudes
from rekernel import burg,compiled

def offset_power(wave,ends,det):
    # Subtract the first *recorded* sample before conversion to float32.
    ref=wave-wave[:1]
    return burg(np.ascontiguousarray(ref.T,dtype=np.float32),ends[:,None]-160+
                np.arange(ref.shape[1])*len(ref),det).astype('f')

def extra(r):
    return r.axis=='2D' and (r.person,r.session,r.task) in [(2,1,'MIOSA'),(16,2,'MIOSA'),(20,1,'OSA')]
def extract(base,cache,local,member,r):
    name=Path(r.source).stem;f=cache/(name+'.npz');log=f.with_suffix('.json')
    backup=local/(name+'.mat')
    if log.exists() and f.exists() and (not extra(r) or backup.exists() and digest(backup)==r.sha256):
        rec=json.loads(log.read_text())
        assert rec['source']==r.source and rec['sha256']==r.sha256 and rec['derived']==digest(f)
        return rec
    raw=member(r.source)
    assert len(raw)==r.bytes and r.sha256==hashlib.sha256(raw).hexdigest() and zipfile.crc32(raw)==r.crc
    if extra(r):
        backup.write_bytes(raw)
        assert digest(backup)==r.sha256
    data,ends,source=raw_signals(raw,r);del raw
    start=source['start'];n=source['n']
    assert (np.diff(start)-40*n[:-1]==r.slack).all() and len(ends)==n.sum()
    det=2 if r.axis=='LR' else 1
    with np.load(base/'ferspec'/f'P{r.person:02d}'/f.name) as q:
        for a,b in [('command','command'),('actual','edge'),('start','start')]:np.testing.assert_array_equal(source[a],q[b])
        np.testing.assert_array_equal(n*40,q['duration'])
    path=base/'repr/Forenzo'/f.name
    ref=json.loads(path.with_suffix('.json').read_text())
    assert ref['sha256']==r.sha256 and ref['derived']==digest(path)
    with np.load(path) as q:
        np.testing.assert_array_equal(q['n'],n)
        old=np.sqrt(q['steps'][:,det].astype(float))
    shifted=offset_power(data,ends,det)
    x=amplitudes(data,ends,'linear' if det==2 else 'mean')
    assert np.isfinite(x).all() and np.isfinite(shifted).all() and x.min()>0 and shifted.min()>0
    witness=base/'fer105'/f.name
    if witness.exists():
        prior=json.loads(witness.with_suffix('.json').read_text())
        assert prior['sha256']==r.sha256 and prior['derived']==digest(witness) and det==1
        with np.load(witness) as a:np.testing.assert_array_equal(a['x'],x)
    a=abs(x-old);b=abs(x-np.sqrt(shifted.astype(float)))
    level=np.abs(data.mean(0))/data.std(0)
    details=dict(source=r.source,axis=r.axis,task=r.task,bytes=r.bytes,sha256=r.sha256,n=r.n,updates=r.steps,
         amplitudes=x.size,prior=int(witness.exists()),first=int(start[0]),tail=int(len(data)-ends[-1]),slack=int(r.slack),
         dc_max=float(level.max()),dc_mean=float(level.mean()),a=float(a.sum()),b=float(b.sum()),
         a_max=float((a/x).max()),b_max=float((b/x).max()),b_improves=int(b.sum()<a.sum()))
    partial=f.with_suffix('.partial')
    with partial.open('wb') as dest:np.savez_compressed(dest,**source,x=x,shifted=shifted)
    partial.replace(f)
    record=dict(**details,derived=digest(f))
    temp=log.with_suffix('.temp');temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(log)
    return record

def unit(job):
    base,cache,local,meta,group=job
    pending=[];done=[]
    for r in group.itertuples():
        f=cache/Path(r.source).with_suffix('.npz').name
        mat=local/f.with_suffix('.mat').name
        if f.exists() and f.with_suffix('.json').exists() and (not extra(r) or mat.exists()):
            done.append(extract(base,cache,local,None,r))
        else:pending.append(r)
    if not pending:return done
    with RecoverableRangeFile(meta) as obj,zipfile.ZipFile(obj) as z:
        def member(name):
            m=z.getinfo(name);obj.fill_member(m)
            return z.read(m)
        return done+[extract(base,cache,local,member,r) for r in pending]

def run(base,cache,local,dest,workers):
    t=pd.read_csv(ROOT/'results/S27/source.csv')
    pack={int(v['name'][7:9]):v for v in json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files'] if v['name'].endswith('.zip')}
    cache.mkdir(exist_ok=True,parents=True);local.mkdir(exist_ok=True,parents=True)
    todo=[(base,cache,local,pack[p],g) for p,g in t.groupby('person')]
    compiled()
    out=[]
    with ProcessPoolExecutor(workers) as pool:
        for k,part in enumerate(pool.map(unit,todo),1):
            out.extend(part)
            if k%5==0:print('validated',k,len(out),flush=True)
    a=pd.DataFrame(out)
    assert len(t)==len(a)==a.sha256.nunique()==2025 and a.prior.sum()==237 and a.n.sum()==50619
    d=a.groupby(['axis','task']).agg(files=('n','size'),trials=('n','sum'),updates=('updates','sum'),
          amplitudes=('amplitudes','sum'),bytes=('bytes','sum'),paired_S105=('prior','sum'),
          abs_original=('a','sum'),abs_centered=('b','sum'),max_rel_original=('a_max','max'),
          max_rel_centered=('b_max','max'),files_improved=('b_improves','sum'),median_dc=('dc_mean','median'),max_dc=('dc_max','max'))
    d['mae_A']=d.abs_original/d.amplitudes;d['mae_B']=d.abs_centered/d.amplitudes
    d['ratio']=d.mae_A/d.mae_B
    dest.mkdir(exist_ok=True,parents=True)
    d.reset_index().to_csv(dest/'source.csv',index=False)
    a.groupby(['axis','task','first','tail','slack']).agg(files=('n','size'),trials=('n','sum')).reset_index().to_csv(dest/'spans.csv',index=False)
    print(d[['files','trials','updates','mae_A','mae_B','max_dc','ratio']].to_string())
if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
