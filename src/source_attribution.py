"""Build strict frequency derivatives on the original un-decimated measurements."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,hashlib,json,io,zipfile,traceback,time
import numpy as np
import pandas as pd
import h5py
from burg_attribution import amplitude,decompose,scale_band
from scalp import LAP,LABELS,PRE
from scalp_source import CHECK
from public_files import ROOT
from stieger_eeg import digest
from forenzo_source import RecoverableRangeFile,ints,string,sha
from stream_input import STEP

def log_energy(x):
    x=x.astype(float)
    p=abs(np.fft.rfft((x-x.mean(-1,keepdims=True))*np.hanning(x.shape[-1])))**2
    f=np.fft.rfftfreq(x.shape[-1],.001)
    return np.stack([np.log(p[...,(f>=a)&(f<b)].sum(-1)) for a,b in [(1,4),(8,16),(32,64),(64,125)]],-1)

def controls(raw):
    if raw.ndim!=4 or raw.shape[-2:]!=(7,840):raise ValueError('Unexpected monitor shape')
    v=raw.astype(float)
    return np.concatenate([v.mean(-1,keepdims=True),v.std(-1,keepdims=True),log_energy(v)],-1)

def compute(x,ref):
    x=x.astype(float)
    assert x.shape==(*ref.shape,840)
    a,f,c,low=decompose(x)
    delta=float(abs(a/ref-1).max())
    assert delta<1e-6,delta
    for w in (a,f,c,low):assert np.isfinite(w).all()
    v=x[-1,-1,-1]
    amp,g=amplitude(v)
    assert abs(np.sum(g))<1e-7
    def test(t):return amplitude(scale_band(v,64,125,np.exp(t)),False)
    err=float(abs((test(.0001)-test(-.0001))/.0002-f[-1,-1,-1,6])/amp)
    assert err<1.e-5,err
    discrepancy=float(max(abs(q.sum(-1)/a-1).max() for q in (c,f)))
    values=dict(amplitude=a,fourier=f,cosine=c,low=low,high_log=log_energy(x)[...,-1])
    return dict(amplitudes=a.size,original_relative_error=delta,additive_error=discrepancy,
                derivative_error=err,gradient_offset=float(abs(g.sum()))),values

def location(base,ds,name):
    return base/'attribution'/ds/(Path(name).stem+'.npz')

def existing(target,expected):
    receipt=target.with_suffix('.json')
    if receipt.is_file() and target.is_file():
        rec=json.loads(receipt.read_text())
        assert digest(target)==rec['hash'] and rec['sha256']==expected
        return rec

def store(target,meta,arrays):
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_suffix('.pending')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    with np.load(tmp) as q:
        for k,v in arrays.items():
            assert np.isfinite(v).all()
            np.testing.assert_array_equal(v,q[k])
    tmp.replace(target)
    meta.update(hash=digest(target))
    target.with_suffix('.json').write_text(json.dumps(meta)+'\n')
    return meta

def stieger(job):
    base,f=job
    r=json.loads(f.with_suffix('.json').read_text())
    path=location(base,'Stieger',r['name'])
    if rec:=existing(path,r['sha256_original']):return [rec]
    assert digest(f)==r['sha256_cache']
    with np.load(f) as wave,np.load(base/'spectral'/f.parent.name/f.name) as raw:
        k=wave['keys']
        np.testing.assert_array_equal(k,raw['keys'])
        mask=k[:,1]==3;k=k[mask]
        assert len(k)==150
        z=wave['lap'][mask]
        idx=np.array([1040,2040,3040])[:,None]+np.arange(840)
        x=z[:,:,idx].transpose(0,2,1,3)
        ref=np.sqrt(raw['power'][mask][:,PRE+STEP-1]).mean(axis=2)
        summary,values=compute(x,ref)
        info=dict(dataset='Stieger',name=r['name'],sha256=r['sha256_original'],bytes=r['bytes'],trials=len(k),**summary)
    return [store(path,info,values)]

def reduce_fer(base,raw,item,r):
    assert len(raw)==r['bytes']==item.file_size and zipfile.crc32(raw)==item.CRC==r['crc'] and sha(raw)==r['sha256']
    path=location(base,'Forenzo',item.filename)
    with np.load(base/'ferspec'/('P%02d'%r['person'])/path.name) as f,h5py.File(io.BytesIO(raw),'r') as q:
        e=q['eeg']
        arr=lambda k:e[k][()].ravel()
        cells=lambda k:[q[x][()].ravel() for x in arr(k)]
        assert string(arr('axis'))=='2D' and arr('fs').item()==1000
        labels=[string(x).upper() for x in cells('labels')]
        assert len(labels)==64 and set(labels)==set(LABELS)|{'M1','M2'}
        s=ints([x.item() for x in cells('event/latency')])-1
        np.testing.assert_array_equal(f['start'],s)
        np.testing.assert_array_equal(f['command'],ints(arr('targets')))
        assert len(s)==r['n']
        data=e['data'][()]
        assert data.shape==(len(arr('times')),68)
        idx=s[:,None,None]+np.array([-2960,-1960,-960])[None,:,None]+np.arange(840)
        assert np.all(idx>=0) and np.all(idx[:,-1,-1]==s-121)
        # Read exactly the permitted samples before any filtering.
        part=data[idx].transpose(0,1,3,2).astype(float)
        del data
        get=lambda k:part[:,:,labels.index(k)]
        front=np.stack([get(a)-get(b) for a,b in [('FP1','FP2'),('F7','F8'),('FPZ','FZ')]],axis=2)
        monitor=controls(np.concatenate([front,part[:,:,64:]],axis=2))
        order=[labels.index(k) for k in LABELS]
        x=LAP@part[:,:,order]
        energies=log_energy(x[:,-1])
        ref=np.sqrt(f['power'][:,PRE+STEP-1]).mean(2)
        summary,values=compute(x[:,:,CHECK].astype('f'),ref)
        values.update(monitor=monitor,scalp_D=energies)
        info=dict(dataset='Forenzo',name=item.filename,bytes=len(raw),sha256=r['sha256'],trials=len(s),**summary)
    return store(path,info,values)

def forenzo(job):
    base,item,recs=job
    names={x['source']:x for x in recs}
    out=[]
    with RecoverableRangeFile(item) as f,zipfile.ZipFile(f) as z:
        for row in z.infolist():
            if row.filename not in names:continue
            r=names.pop(row.filename)
            path=location(base,'Forenzo',row.filename)
            if rec:=existing(path,r['sha256']):
                out.append(rec);continue
            pilot=base/'inspection'/Path(row.filename).name
            if pilot.is_file():raw=pilot.read_bytes()
            else:
                f.fill_member(row)
                raw=z.read(row)
            out.append(reduce_fer(base,raw,row,r))
            del raw
    assert not names
    return out

def work(base,pilot):
    samples=pd.read_csv(ROOT/'results/S27/source.csv')
    for item in json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files']:
        if not item['name'].endswith('.zip'):continue
        p=int(item['name'][7:9])
        t=samples[(samples.person==p)&(samples.axis=='2D')]
        if pilot:
            if p!=3:continue
            t=t[t.source.str.endswith('Subject03_Session1_2D_MIOSA2_R02.mat')]
        yield forenzo,(base,item,t.to_dict('records'))
    for f in sorted((base/'central').glob('V??/S??.npz')):
        if int(f.parent.name[1:])<5:continue
        if pilot and (f.parent.name,f.name)!=('V05','S01.npz'):continue
        yield stieger,(base,f)

def safe(job):
    f,x=job
    try:return f(x)
    except Exception as e:
        loc=traceback.extract_tb(e.__traceback__)[-1]
        print('failure',f.__name__,x[1]['name'] if f==forenzo else x[1].name,loc.lineno,type(e).__name__,str(e)[:100],flush=True)
        return []

def run(base,dest,jobs,pilot=False):
    tasks=list(work(base,pilot))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=[r for block in pool.map(safe,tasks) for r in block]
    d=pd.DataFrame(rows)
    print('files checked',len(d),flush=True)
    assert len(d)==(2 if pilot else 1475) and d.sha256.nunique()==len(d)
    q=d.groupby('dataset').agg(files=('name','size'),trials=('trials','sum'),bytes=('bytes','sum'),
        values=('amplitudes','sum'),amplitude_max=('original_relative_error','max'),band_sum_max=('additive_error','max'),
        direction_max=('derivative_error','max'),constant_max=('gradient_offset','max'))
    print(q.to_string())
    if pilot:return
    assert q.loc['Stieger','trials']==52500 and q.loc['Forenzo','trials']==28124
    dest.mkdir(exist_ok=True,parents=True)
    d.drop(columns='hash').sort_values(['dataset','name']).to_csv(dest/'source.csv',index=False)
    q.to_csv(dest/'checks.csv')

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),'--pilot' in sys.argv[4:])
