"""S87. Verified second view of Forenzo one-axis time series at 1 kHz."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import io,json,zipfile,sys,time
import numpy as np
import h5py
import pandas as pd
from forenzo_source import RecoverableRangeFile,sha,ints,string
from representation_source import matrix,prior,ROOT
from rekernel import burg,verify
from stieger_eeg import digest

def records():
    t=pd.read_csv(ROOT/'results/S27/source.csv')
    one=t[t.axis!='2D']
    assert len(one)==900
    return one
def inspect(raw,r,base):
    assert len(raw)==r['bytes'] and sha(raw)==r['sha256'] and zipfile.crc32(raw)==r['crc']
    f=base/'ferspec'/('P%02d'%r['person'])/Path(r['source']).with_suffix('.npz').name
    prior(f,r['sha256'])
    with np.load(f) as z,h5py.File(io.BytesIO(raw)) as h:
        e=h['eeg']
        assert z['first']==-96 and string(e['axis'][()])==r['axis'] and int(e['fs'][()].item())==1000
        names=[string(h[k][()]).upper() for k in e['labels'][()].ravel()]
        W=matrix(names,6)
        data=e['data'][()]
        assert data.shape[1]==68 and len(names)==64
        wave=np.ascontiguousarray(W@np.asarray(data[:,:64].T,float),dtype='f')
        del data
        start=ints([h[k][()].item() for k in e['event/latency'][()].ravel()])-1
        dur=ints([h[k][()].item() for k in e['event/duration'][()].ravel()])
        np.testing.assert_array_equal(z['start'],start)
        np.testing.assert_array_equal(z['duration'],dur)
        n=dur//40
        assert n.sum()==r['steps'] and (n*40==dur).all() and (np.diff(start)-dur[:-1]==r['slack']).all()
        assert len(n)==r['n'] and len(n)==len(start)
        i,k=np.where(np.arange(1,n.max()+1)[None]<=n[:,None])
        pos=start[i]+40*(k+1)-160
        assert pos.min()>=0 and (pos+160).max()<=wave.shape[1]
        V=burg(wave,pos[:,None]+np.arange(6)*wave.shape[1],1)
        err=np.max(abs(V/z['power'][i,k+97]-1))
        assert np.isfinite(V).all() and err<1.e-6
    return dict(wave=wave,start=start,n=n),dict(samples=wave.shape[1],checks=V.size,max_relative=err)
def item(job):
    base,cache,info,refs=job
    def pending():
        for r in refs:
            dest=cache/Path(r['source']).with_suffix('.npz').name
            receipt=dest.with_suffix('.json')
            if not (dest.is_file() and receipt.is_file()):yield r,dest,receipt
            else:
                old=json.loads(receipt.read_text())
                assert old['sha256']==r['sha256'] and old['derived']==digest(dest)
    todo=list(pending())
    if not todo:return
    with RecoverableRangeFile(info) as source,zipfile.ZipFile(source) as archive:
        for r,dest,receipt in todo:
            z=archive.getinfo(r['source'])
            source.fill_member(z)
            arrays,check=inspect(archive.read(z),r,base)
            stage=dest.with_suffix('.new')
            with stage.open('wb') as f:np.savez(f,**arrays)
            with np.load(stage) as q:
                for k,v in arrays.items():np.testing.assert_array_equal(q[k],v)
            stage.replace(dest)
            keep={k:r[k] for k in ['source','sha256','crc','bytes','n','steps','slack']}
            stage.write_text(json.dumps(dict(keep,**check,derived=digest(dest)),indent=1)+'\n')
            stage.replace(receipt)
    print(info['name'],len(todo),'files',source.down,'bytes downloaded',flush=True)

def run(base,cache,dest,threads,upper):
    assert __debug__ and 1<=threads<=4 and 1<=upper<=25
    verify();cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    t=records()
    pack=json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files']
    jobs=[]
    for entry in pack:
        if not entry['name'].endswith('.zip'):continue
        p=int(entry['name'][7:9])
        if p<=upper:jobs.append((base,cache,entry,t[t.person==p].to_dict('records')))
    assert len(jobs)==upper
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=threads) as pool:list(pool.map(item,jobs))
    table=[]
    for r in t[t.person<=upper].itertuples():
        f=cache/Path(r.source).with_suffix('.npz').name
        z=json.loads(f.with_suffix('.json').read_text())
        assert z.pop('derived')==digest(f) and z['sha256']==r.sha256
        table.append(z)
    out=pd.DataFrame(table)
    assert len(out)==36*upper and out.sha256.nunique()==len(out)
    print(out.sum(numeric_only=True), 'max',out.max_relative.max(),'time',round(time.monotonic()-start))
    if upper in (4,25):
        dest.mkdir(parents=True,exist_ok=True)
        out.to_csv(dest/('source.csv' if upper==25 else 'development.csv'),index=False)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),*map(int,sys.argv[4:]))
