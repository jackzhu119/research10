"""S47. Reread publisher originals for all 62 shared scalp amplitude streams."""
from pathlib import Path
import io,tempfile,zipfile,json,traceback,argparse,time
from concurrent.futures import ProcessPoolExecutor
import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scalp import LABELS,LAP,full_clock,PRE,BANDS
from public_files import rows,ROOT,download
from forenzo_source import RecoverableRangeFile,string,ints,PADS,sha
from stieger_eeg import digest
from stream_input import STEP
from rekernel import verify

CHECK=[LABELS.index(k) for k in PADS]
def check_prior(amp,pre,power,n):
    a0=np.sqrt(np.concatenate([t[STEP:STEP+k] for t,k in zip(power,n)]))
    b0=np.sqrt(power[:,PRE+STEP-1]).mean(2)
    err=[float(abs(v/r-1).max()) for v,r in [(amp[:,CHECK],a0),(pre[:,:,CHECK,1],b0)]]
    assert max(err)<1e-6,err
    cached=max(float(abs(v.astype('f')/r-1).max()) for v,r in [(amp[:,CHECK],a0),(pre[:,:,CHECK,1],b0)])
    assert cached<1e-6
    return dict(double_step_error=err[0],double_pre_error=err[1],stored_relative_error=cached,
                compared=amp.shape[0]*6+len(n)*18)

def output(base,study,name):
    return base/'scalp'/study/(Path(name).stem+'.npz')

def cached(target,h):
    rec=target.with_suffix('.json')
    if target.exists() and rec.exists():
        info=json.loads(rec.read_text())
        assert info['sha256']==h and info['derived']==digest(target)
        return info

def store(path,info,n,y,amp,pre):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    vals=dict(n=n,command=y,steps=amp.astype('f'),pre=pre.astype('f'),channels=np.array(LABELS),centers=np.array(BANDS))
    with temp.open('wb') as f:np.savez_compressed(f,**vals)
    with np.load(temp) as d:
        for k,a in vals.items():np.testing.assert_array_equal(d[k],a)
    temp.replace(path)
    info.update(trials=len(n),frames=int(n.sum()),derived=digest(path))
    receipt=path.with_suffix('.json')
    stage=receipt.with_suffix('.json.new')
    stage.write_text(json.dumps(info,indent=2)+'\n')
    stage.replace(receipt)
    return info

def stieger_job(job):
    base,p,v,number,expected=job
    meta=rows()[p,v]
    target=output(base,'Stieger',meta['name'])
    if record:=cached(target,expected):return [record]
    ref=f'V{v:02d}/S{p:02d}.npz'
    with np.load(base/'spectral'/ref) as q,np.load(base/'posterior'/ref) as t:
        k=q['keys'];idx=np.flatnonzero(k[:,1]==3);k=k[idx]
        np.testing.assert_array_equal(k,t['keys'])
        power=np.concatenate([q['power'][idx],t['power']],axis=2)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        raw,h=download(Path(tmp),meta)
        assert h==expected
        b=loadmat(raw,squeeze_me=True,struct_as_record=False,variable_names=['BCI'])['BCI']
        assert len(b.TrialData)==meta['trials'] and b.SRATE==1000
    names=[str(s).upper() for s in b.chaninfo.label]
    assert sorted(names)==sorted(LABELS)
    order=[names.index(s) for s in LABELS]
    n=k[:,6]//40
    start=np.r_[0,np.cumsum(3000+40*n)[:-1]]+3000
    wave=np.empty((len(LABELS),int((3000+40*n).sum())),dtype='f')
    for j,i in enumerate(idx):
        r=b.TrialData[i];end=int(r.resultind)-1
        assert r.targetnumber==k[j,4] and end==4000+40*n[j] and r.tasknumber==3
        assert np.array_equal(b.time[i],np.arange(len(b.time[i]))-2000)
        raw=np.asarray(b.data[i][order,1000:end],dtype='d')
        assert np.isfinite(raw).all()
        wave[:,start[j]-3000:start[j]+40*n[j]]=LAP@raw
    del b
    amp,pre,witness=full_clock(wave,start,n,number)
    info=dict(dataset='Stieger',name=meta['name'],bytes=meta['size'],sha256=h,witness=witness,
              **check_prior(amp,pre,power,n))
    return [store(target,info,n,k[:,4],amp,pre)]

def fer_record(base,item,raw,number,ref):
    assert item.file_size==len(raw)==ref['bytes'] and zipfile.crc32(raw)==item.CRC==ref['crc']
    h=sha(raw)
    assert h==ref['sha256']
    target=output(base,'Forenzo',item.filename)
    old=base/'ferspec'/('P%02d'%ref['person'])/target.name
    with np.load(old) as q,h5py.File(io.BytesIO(raw)) as native:
        e=native['eeg']
        read=lambda k:e[k][()].reshape(-1)
        cell=lambda k:[native[t][()].reshape(-1) for t in read(k)]
        assert int(read('fs')[0])==1000 and string(read('axis'))=='2D'
        assert int(string(read('run')).lstrip('R'))==ref['native_run'] and string(read('task'))==ref['native_task']
        y=ints(read('targets'));start=ints([t.item() for t in cell('event/latency')])-1
        n=ints([t.item() for t in cell('event/duration')])//40
        for prev,val in [('command',y),('start',start),('duration',40*n)]:
            np.testing.assert_array_equal(q[prev],val)
        labels=[string(t).upper() for t in cell('labels')]
        assert len(set(labels))==len(labels)==64 and set(labels)-set(LABELS)=={'M1','M2'}
        order=[labels.index(s) for s in LABELS]
        data=np.asarray(e['data'][()][:,order],dtype='d')
        assert np.isfinite(data).all()
        wave=np.ascontiguousarray(LAP@data.T,dtype='f')
        del data
        amp,pre,witness=full_clock(wave,start,n,number)
        info=dict(dataset='Forenzo',name=item.filename,bytes=len(raw),sha256=h,witness=witness,
                  **check_prior(amp,pre,q['power'],n))
    return store(target,info,n,y,amp,pre)

def fer_job(job):
    base,source,records=job
    results=[]
    files={x['source']:(i,x) for i,x in records}
    with RecoverableRangeFile(source) as h,zipfile.ZipFile(h) as z:
        for item in z.infolist():
            if item.filename not in files:continue
            number,ref=files.pop(item.filename)
            target=output(base,'Forenzo',item.filename)
            if info:=cached(target,ref['sha256']):results.append(info);continue
            local=base/'inspection'/Path(item.filename).name
            if local.is_file():raw=local.read_bytes()
            else:
                h.fill_member(item)
                raw=z.read(item)
            r=fer_record(base,item,raw,number,ref)
            results.append(r)
            del raw
    assert not files
    return results

def worker(job):
    f,j=job
    try:return f(j)
    except Exception as e:
        trace=traceback.extract_tb(e.__traceback__)[-1]
        desc=j[1]['name'] if f==fer_job else list(j[1:3])
        print('failed',str(desc),Path(trace.filename).name,trace.lineno,type(e).__name__,str(e).split('http')[0][:180],flush=True)
        return []

def work(base,pilot=False):
    early=pd.read_csv(ROOT/'results/S28/early_source/source.csv').set_index('name')
    fr=pd.read_csv(ROOT/'results/S27/source.csv')
    info=fr[fr.axis=='2D'].reset_index(drop=True)
    assert len(early)==248 and len(info)==1125
    for item in json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files']:
        if not item['name'].endswith('.zip'):continue
        p=int(item['name'][7:9])
        if pilot and p!=3:continue
        z=info[info.person==p]
        if pilot:z=z[z.source.str.endswith('Subject03_Session1_2D_MIOSA2_R02.mat')]
        yield fer_job,(base,item,[(i,x.to_dict()) for i,x in z.iterrows()])
    for i,((p,v),r) in enumerate(sorted((key,x) for key,x in rows().items() if key[1]<=4)):
        if pilot and (p,v)!=(1,1):continue
        yield stieger_job,(base,p,v,i,early.loc[r['name']].sha256_original)

def run(base,dest,jobs,pilot):
    assert __debug__
    assert 1<=jobs<=3
    verify()
    todo=list(work(base,pilot))
    started=time.monotonic()
    all_rows=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,r in enumerate(pool.map(worker,todo),1):
            all_rows.extend(r)
            if i%10==0 or i==len(todo):
                print('processed',i,len(todo),len(all_rows),round(time.monotonic()-started),flush=True)
    d=pd.DataFrame(all_rows)
    assert len(d)==(2 if pilot else 1373) and d.sha256.nunique()==len(d)
    q=d.groupby('dataset').agg(files=('name','size'),trials=('trials','sum'),steps=('frames','sum'),bytes=('bytes','sum'),
        witness_max=('witness','max'),compared=('compared','sum'),fp32_max=('stored_relative_error','max'))
    print(q.to_string())
    if pilot:return
    assert q.loc['Stieger','trials']==37200 and q.loc['Forenzo','trials']==28124
    dest.mkdir(exist_ok=True,parents=True)
    d.drop(columns='derived').sort_values(['dataset','name']).to_csv(dest/'source.csv',index=False)
    q.to_csv(dest/'checks.csv')
    pd.DataFrame(LAP,index=LABELS,columns=LABELS).to_csv(dest/'montage.csv',index_label='sensor')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    run(a.base,a.dest,a.jobs,a.pilot)
