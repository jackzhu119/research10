"""Full observation-space recovery in the public Wang 2D BCI2000 subset."""
import sys,json,io,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import h5py
import numpy as np
import pandas as pd
from external_eeg import readstring,meta,ROOT
from forenzo_source import RecoverableRangeFile,sha
from stieger_eeg import digest
from scalp import LABELS,LAP
from wide_data import SMALL
from rekernel import burg

def source(one=False):
    frame=pd.read_csv(ROOT/'results/S31/source/wang.csv')
    if one:
        d=frame[frame.axis.isin(['LR','UD'])]
        assert len(d)==200 and d.n.sum()==7560
        return d
    d=frame[frame.axis=='2D']
    assert len(d)==132 and d.n.sum()==7040
    return d

def file(base,name):
    return base/'wang_full'/(Path(name).stem+'.npz')

def reduce(base,r,raw):
    assert len(raw)==r.bytes and sha(raw)==r.sha256 and zipfile.crc32(raw)==r.crc
    path=file(base,r.source)
    original=base/'wang'/path.name
    rec=json.loads(original.with_suffix('.json').read_text())
    assert digest(original)==rec['derived'] and rec['sha256']==r.sha256
    with np.load(original) as q,h5py.File(io.BytesIO(raw)) as f:
        g=f['runData'];m=g['meta']
        assert m['sampling_rate_hz'][()].item()==1000
        a=[f[x] for x in f['#subsystem#/MCOS'][()].ravel()]
        idx=int(m['run'][()].ravel()[4])+7
        labels=[v.upper() for v in readstring(a[idx+3])]
        assert sorted(labels)==sorted(LABELS),labels
        order=[labels.index(x) for x in LABELS]
        n=q['duration']//40
        assert q['first']==4 and len(n)==r.n
        power=q['power']
        amps=[];compare=[];center=[]
        for i,ref in enumerate(g['trialSignal'][()].ravel()):
            raw_trial=f[ref][()].astype(float)
            assert raw_trial.shape==(62,n[i]*40)
            v=np.ascontiguousarray(LAP@raw_trial[order],dtype='f')
            center.append(v[SMALL[:2]].T)
            ix=40*np.arange(n[i]-3)
            if not len(ix):continue
            z=burg(v,ix[:,None]+np.arange(len(labels))*v.shape[1],1)
            assert (z>0).all() and np.isfinite(z).all()
            amps.append(np.sqrt(z))
            compare.append(power[i,:len(ix)])
    full=np.concatenate(amps).astype('f')
    y=np.sqrt(np.concatenate(compare))
    error=abs(full[:,SMALL]/y-1).max()
    assert error<1.e-6
    assert len(full)==np.maximum(n-3,0).sum()
    arrays=dict(channels=np.array(LABELS),amp=full,n=n,central=np.concatenate(center))
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,**arrays)
    with np.load(temp) as q:
        for k,v in arrays.items():np.testing.assert_array_equal(q[k],v)
    temp.replace(path)
    d=dict(source=r.source,bytes=r.bytes,sha256=r.sha256,crc=r.crc,n=len(n),short=sum(n<4).item(),
           complete_windows=len(full),checked=y.size,relative_error=error.item(),derived=digest(path))
    path.with_suffix('.json').write_text(json.dumps(d)+'\n')
    return d

def batch(job):
    base,people,one=job
    rows=source(one);rows=rows[rows.person.isin(people)]
    out=[]
    with RecoverableRangeFile(meta('wang_v1')[0]) as handle,zipfile.ZipFile(handle) as z:
        for r in rows.itertuples():
            path=file(base,r.source)
            if path.is_file() and path.with_suffix('.json').is_file():
                rec=json.loads(path.with_suffix('.json').read_text())
                assert rec['sha256']==r.sha256 and rec['derived']==digest(path)
            else:
                zi=z.getinfo(r.source);handle.fill_member(zi)
                rec=reduce(base,r,z.read(zi))
            out.append(rec)
    return out

def run(base,dest,n,one=False):
    with ProcessPoolExecutor(max_workers=n) as pool:
        q=pd.DataFrame([r for group in pool.map(batch,[(base,a,one) for a in np.array_split(np.arange(1,9),n)]) for r in group])
    assert len(q)==q.sha256.nunique()==(200 if one else 132)
    dest.mkdir(exist_ok=True,parents=True)
    q.sort_values('source').drop(columns='derived').to_csv(dest/'source.csv',index=False)
    print(q[['n','short','bytes','complete_windows','checked']].sum().to_string(),q.relative_error.max())

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]==["one"])
