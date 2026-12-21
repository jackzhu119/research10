"""S105. CRC and hash checked independent extraction for the entry-state tests."""
from pathlib import Path
import io,sys,hashlib,json,zipfile,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import h5py
from native_signal import laplacians,amplitudes
from forenzo_source import RecoverableRangeFile
from public_files import ROOT

def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def text(dataset):
    return ''.join(chr(int(x)) for x in dataset[()].ravel()).strip()

def raw_signals(raw,r):
    with h5py.File(io.BytesIO(raw)) as f:
        g=f['eeg']
        assert set(g)==set('axis data event fs labels outcome results run session subject targets task times'.split())
        assert set(g['event'])=={'duration','latency','type'}
        def word(k):
            x=g[k]
            return text(x) if x.attrs['MATLAB_class']==b'char' else str(int(x[()].item()))
        def ints(k):
            out=g[k][()].ravel()
            assert np.array_equal(out,out.astype(int))
            return out.astype(int)
        for key,value in [('subject',r.person),('session',r.session),('run',r.native_run)]:
            assert int(word(key).lstrip('R'))==value
        assert word('axis')==r.axis and word('task')==r.native_task and word('fs')=='1000'
        y=ints('targets');u=ints('results')
        np.testing.assert_array_equal(ints('outcome'),np.where(u==0,0,np.where(y==u,1,-1)))
        def refs(k):return [f[v] for v in g[k][()].ravel()]
        assert set(text(v) for v in refs('event/type'))=={'TrialStart'}
        latency,dur=[np.array([v[()].item() for v in refs('event/'+k)]) for k in ('latency','duration')]
        assert np.array_equal(latency,latency.astype(int)) and np.all(dur%40==0)
        start=latency.astype(int)-1;n=dur.astype(int)//40
        assert (np.diff(start)>=n[:-1]*40).all() and len(y)==len(n)==r.n and n.sum()==r.steps
        names=[text(v).upper() for v in refs('labels')]
        assert len(names)==64 and g['data'].shape[1]==68
        data=laplacians(g['data'][:,:64],names)
    ends=np.concatenate([s+40*np.arange(1,i+1) for s,i in zip(start,n,strict=True)])
    return data,ends,dict(n=n,command=y,actual=u,start=start)

def read(raw,r):
    assert r.axis=='2D'
    data,ends,metadata=raw_signals(raw,r)
    a=amplitudes(data,ends)
    assert np.isfinite(a).all() and a.min()>0
    return dict(x=a,**metadata)

def checked(base,cache,member,r):
    name=Path(r.source).stem
    out=cache/(name+'.npz');receipt=out.with_suffix('.json')
    if out.exists() and receipt.exists():
        rec=json.loads(receipt.read_text())
        assert digest(out)==rec['derived'] and rec['sha256']==r.sha256
        return rec
    raw=member(r.source)
    assert len(raw)==r.bytes and hashlib.sha256(raw).hexdigest()==r.sha256 and zipfile.crc32(raw)==r.crc
    items=read(raw,r)
    with np.load(base/'ferspec'/f'P{r.person:02d}'/(name+'.npz')) as q:
        for f in ['command','start']:np.testing.assert_array_equal(items[f],q[f])
        np.testing.assert_array_equal(q['edge'],items['actual'])
        np.testing.assert_array_equal(q['duration'],40*items['n'])
    with np.load(base/'repr/Forenzo'/(name+'.npz')) as a:
        orig=np.sqrt(a['steps'][:,1].astype(float))
        err=abs(items['x']-orig)
        rel=err/orig
    temp=out.with_suffix('.part')
    with temp.open('wb') as f:np.savez_compressed(f,**items)
    temp.replace(out)
    rec=dict(source=r.source,person=int(r.person),session=int(r.session),task=r.task,run=int(r.native_run),
             sha256=r.sha256,derived=digest(out),bytes=int(r.bytes),n=int(r.n),steps=int(r.steps),
             amplitudes=int(err.size),max_abs=float(err.max()),max_rel=float(rel.max()),sum_abs=float(err.sum()))
    receipt.write_text(json.dumps(rec,indent=2)+'\n')
    return rec

def subset():
    a=pd.read_csv(ROOT/'results/S27/source.csv')
    exception=(a.person.eq(9)&a.session.eq(2))|(a.person.eq(20)&a.session.eq(3))
    t=a[a.axis.eq('2D')&(a.task.eq('MIOSA2')|(a.task.str.startswith('MIOSA')&exception))]
    assert len(t)==237 and t.task.eq('MIOSA2').sum()==225
    return t

def unit(job):
    base,cache,meta,g=job
    out=[]
    with RecoverableRangeFile(meta) as src,zipfile.ZipFile(src) as z:
        def member(name):
            info=z.getinfo(name);src.fill_member(info)
            return z.read(info)
        for r in g.itertuples():out.append(checked(base,cache,member,r))
    return out

def run(base,cache,dest,workers):
    a=subset();cache.mkdir(exist_ok=True,parents=True)
    m={int(v['name'][7:9]):v for v in json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files'] if v['name'].endswith('.zip')}
    jobs=[(base,cache,m[p],g) for p,g in a.groupby('person')]
    with ProcessPoolExecutor(workers) as pool:
        parts=[]
        for i,x in enumerate(pool.map(unit,jobs),1):
            parts.extend(x)
            if i%5==0:print('checked',len(parts),flush=True)
    z=pd.DataFrame(parts)
    assert len(z)==z.sha256.nunique()==len(a)
    table=z.groupby('task').agg(files=('sha256','size'),bytes=('bytes','sum'),trials=('n','sum'),steps=('steps','sum'),
            amplitudes=('amplitudes','sum'),max_abs=('max_abs','max'),max_rel=('max_rel','max'),sum_abs=('sum_abs','sum'))
    table['mean_absolute']=table.sum_abs/table.amplitudes
    dest.mkdir(exist_ok=True,parents=True)
    table.drop(columns='sum_abs').reset_index().to_csv(dest/'source.csv',index=False)
    print(table.to_string())
if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
