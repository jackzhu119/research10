"""Acquire, verify and reduce public source recordings. No participant metadata saved.
Stieger et al. Scientific Data 2021, Figshare 13123148.v1, CC BY 4.0.
"""
import sys,json,hashlib,os,traceback,time,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
import numpy as np
from scipy.io import loadmat
from public_files import rows,download
SENSORS={'C3':'C1 C5 FC3 CP3','C4':'C2 C6 FC4 CP4','P3':'P5 P1 CP3 PO3','P4':'P2 P6 CP4 PO4',
         'F3':'F1 F5 AF3 FC3','F4':'F2 F6 AF4 FC4'}
INTERVALS=((11,13),(8,30),(18,26))
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def assemble(data,info,archives=None,*,loaded=None):
    """Only phase-local spectral summaries plus the two central Laplacians."""
    b=loaded if loaded is not None else loadmat(data,squeeze_me=True,struct_as_record=False,variable_names=['BCI'])['BCI']
    labels=[str(s).upper() for s in b.chaninfo.label]
    assert len(labels)==len(set(labels)) and b.SRATE==1000
    noise=np.atleast_1d(b.chaninfo.noisechan).ravel()
    if noise.size:
        assert np.isfinite(noise).all() and np.array_equal(noise,noise.astype(int)) and noise.min()>=1 and noise.max()<=len(labels)
    bad=set(labels[int(i)-1] for i in noise)
    contacts=[set([k,*v.split()]) for k,v in SENSORS.items()]
    flag=np.array([bool(s&bad) for s in contacts])
    projection=np.zeros((len(SENSORS),len(labels)))
    for i,(s,others) in enumerate(SENSORS.items()):
        projection[i,labels.index(s)]=1
        projection[i,[labels.index(q) for q in others.split()]]=-.25
    n=info['trials']
    assert len(b.data)==len(b.time)==len(b.TrialData)==len(b.positionx)==len(b.positiony)==n
    if archives is not None:
        from scipy.io import loadmat as mat
        import io
        which='StiegerEvents-V1-4.zip' if int(info['name'].split('_')[-1][:-4])<=4 else 'StiegerEvents-Later.zip'
        with ZipFile(archives/which) as z:
            raw=z.read(info['name']+'.TrialData')
        assert hashlib.sha256(raw).hexdigest()==info['trial_sha256']
        header=b'MATLAB 5.0 MAT-file'.ljust(116)+bytes(8)+b'\0\1IM'
        ref=mat(io.BytesIO(header+raw[:40]+b'\x01\x00\x01\x00Y\x00\x00\x00'+raw[48:]),squeeze_me=True,struct_as_record=False)['Y']
        for k in ref[0]._fieldnames:
            np.testing.assert_array_equal([getattr(r,k) for r in b.TrialData],[getattr(r,k) for r in ref])
    keys=[]
    last=max(int(r.resultind) for r in b.TrialData)
    assert 4000<last<=12000
    data_c=np.full((n,2,last),np.nan,dtype='float32')
    positions=np.full((n,151,2),np.nan)
    power=np.full((n,4,6,3),np.nan)
    whole=np.full((n,4,len(labels),3),np.nan,dtype=np.float32)
    taper=np.hanning(1000)
    invalid_raw=0
    for i,(r,raw,t,sx,sy) in enumerate(zip(b.TrialData,b.data,b.time,b.positionx,b.positiony,strict=True)):
        assert (raw.shape==(len(labels),len(t)) and np.array_equal(t,np.arange(len(t))-2000))
        assert len(sx)==len(sy)==len(t)
        assert t[2000]==0 and t[4000]==2000
        assert not np.isfinite(sx[:4000]).any() and not np.isfinite(sy[:4000]).any()
        end=int(r.resultind)
        assert end==r.resultind and 4000<end<=len(t)
        y=int(r.targetnumber);u=0 if np.isnan(r.targethitnumber) else int(r.targethitnumber)
        assert (u==0)==np.isnan(r.result) and (y==u)==(r.result==1)
        keys.append([i,int(r.tasknumber),int(r.runnumber),int(r.trialnumber),y,u,end-4001,int(r.artifact)])
        grid=np.arange(4000,min(end,10001),40)
        positions[i,:len(grid)]=np.column_stack([sx[grid],sy[grid]])
        # Compute in float64, then cache the reduced trace at original file precision.
        signals=np.asarray(raw[:,:end],dtype=np.float64)
        if not np.isfinite(signals).all():
            invalid_raw+=1
            lap=np.stack([signals[labels.index(s)]-signals[[labels.index(z) for z in pads.split()]].mean(0)
                           for s,pads in SENSORS.items()])
        else:lap=projection@signals
        data_c[i,:,:end]=lap[:2]
        x=np.vstack([lap[:,:4000],signals[:,:4000]]).reshape(-1,4,1000).transpose(1,0,2)
        spec=abs(np.fft.rfft((x-x.mean(axis=2,keepdims=True))*taper,axis=2)[:,:,:31])**2
        block=np.stack([spec[:,:,a:b+1].sum(2) for a,b in INTERVALS],axis=-1)
        with np.errstate(divide='ignore',invalid='ignore'):
            pwr=np.log(np.where(block>0,block,np.nan))
        power[i]=pwr[:,:6]
        whole[i]=pwr[:,6:]
    keys=np.asarray(keys,int)
    assert np.all(np.isin(keys[:,1],[1,2,3])) and np.all(np.isin(keys[:,4],range(1,5)))
    return dict(keys=keys,lap=data_c,grid=positions,power=power,scalp=whole,labels=np.array(labels),
        sensor_names=np.array(list(SENSORS)),noisy=flag,raw_noisy=np.isin(labels,list(bad))),invalid_raw

def check(path,receipt,meta):
    record=json.loads(receipt.read_text())
    assert record['sha256_cache']==digest(path)
    assert record['publisher_md5']==meta['md5'] and record['trials']==meta['trials']
    assert record['name']==meta['name']
    return record

def process(job):
    target,archive,pilot,person,visit,meta=job
    folder=target/f'V{visit:02d}'
    folder.mkdir(exist_ok=True,parents=True)
    cache=folder/f'S{person:02d}.npz'
    receipt=cache.with_suffix('.json')
    if cache.exists() and receipt.exists():return check(cache,receipt,meta)
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                base=pilot if pilot and (pilot/meta['name']).is_file() else Path(tmp)
                original,fingerprint=download(base,meta)
                result,invalid=assemble(original,meta,archive)
                work=Path(tmp)/'ready.npz'
                np.savez_compressed(work,**result)
                record=dict(name=meta['name'],publisher_md5=meta['md5'],bytes=meta['size'],sha256_original=fingerprint,
                    trialdata_compared=archive is not None,sha256_cache=digest(work),trials=len(result['keys']),
                    raw_nonfinite_trials=invalid,missing_central_powers=int(np.isnan(result['power'][:,:,:2]).sum()),
                    flagged_central_laplacian=bool(result['noisy'][:2].any()),attempt=attempt+1)
                with np.load(work) as f:
                    for key,value in result.items():np.testing.assert_array_equal(f[key],value)
                work.replace(cache)
                receipt.write_text(json.dumps(record,indent=2)+'\n')
                return check(cache,receipt,meta)
        except Exception as exc:
            trace=traceback.extract_tb(exc.__traceback__)[-1]
            print('failed',person,visit,type(exc).__name__,Path(trace.filename).name,trace.lineno,flush=True)
            if isinstance(exc,(AssertionError,ValueError,IndexError,KeyError)):
                detail=str(exc).split('http')[0][:150]
                print(detail,flush=True)
                if not 'HTTP' in detail:break
            if attempt<2:time.sleep(2**(attempt+2))
    return dict(name=meta['name'],failed=True)

def main():
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('target',type=Path)
    a.add_argument('visits',nargs='+',type=int)
    a.add_argument('--verify-trials',type=Path)
    a.add_argument('--pilot',type=Path)
    a.add_argument('--people',nargs='+',type=int)
    a.add_argument('--jobs',type=int,default=2)
    args=a.parse_args()
    assert __debug__ and 1<=args.jobs<=3
    files=rows()
    work=[(args.target,args.verify_trials,args.pilot,p,v,files[p,v]) for v in args.visits for p in (args.people or range(1,63)) if (p,v) in files]
    assert work
    begin=time.monotonic()
    logs=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,item in enumerate(pool.map(process,work),1):
            logs.append(item)
            if i%5==0 or i==len(work):print(i,len(work),'success',sum('failed' not in l for l in logs),'seconds',round(time.monotonic()-begin),flush=True)
    if not all('failed' not in r for r in logs):raise SystemExit(1)
if __name__=='__main__':main()
