"""Forenzo & He 23677098.v1 original 1D data. Extraction only, no effect statistics."""
from pathlib import Path
import json,zipfile,hashlib,io,re,time,traceback,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import h5py
from forenzo_source import RangeFile,string,ints,sha
from overlap import NEIGHBORS,DIPOLES,ROI,spectrum
ROOT=Path(__file__).resolve().parents[1]
def extract(raw,key):
    p,v,dim,task,r=key
    with h5py.File(io.BytesIO(raw)) as f:
        e=f['eeg']
        def value(k):return e[k][:].flatten()
        def references(k):return [f[t][:].flatten() for t in value(k)]
        def num(k):return int(string(value(k))) if e[k].attrs.get('MATLAB_class')==b'char' else int(value(k).item())
        assert num('subject')==p and num('session')==v
        nt=string(value('task'));na=string(value('axis'));nr=int(string(value('run')).lstrip('R'))
        assert int(value('fs').item())==1000
        assert set(string(q) for q in references('event/type'))=={'TrialStart'}
        y,u,h=[ints(value(k)) for k in ('targets','results','outcome')]
        lat,duration=[ints([a.item() for a in references('event/'+k)]) for k in ('latency','duration')]
        lat=lat-1
        assert len(y)==len(u)==len(h)==len(lat)==len(duration)>1
        assert np.isin(y,[1,2]).all() and np.isin(u,[0,1,2]).all()
        assert np.array_equal(h,np.where(u==0,0,np.where(y==u,1,-1)))
        assert np.all(duration>0)
        labels=[string(t).upper() for t in references('labels')]
        assert len(labels)==len(set(labels))==64
        x=e['data'][()]
        times=value('times')
        assert x.shape==(len(times),68)
        # Some native time arrays differ from integer milliseconds by <1 ulp
        # of the recording span. No rounding of event indices is allowed.
        np.testing.assert_allclose(times-times[0],np.arange(len(times)),rtol=0,atol=4*np.spacing(float(len(times))))
        assert np.all(lat>=0) and np.all(lat+duration<=len(x))
    n=len(y)
    slack=np.diff(lat)-duration[:-1]
    if not np.all(slack==slack[0]) or slack[0] not in (4000,4480):
        raise ValueError('nonuniform slack: '+str(np.unique(slack)))
    lap=np.stack([x[:,labels.index(s[0])]-x[:,[labels.index(k) for k in s[1:]]].mean(1) for s in NEIGHBORS])
    dp=np.stack([x[:,labels.index(j)]-x[:,labels.index(k)] for j,k in DIPOLES])
    roi=[labels.index(k) for k in ROI]
    assert np.isfinite(lap).all() and np.isfinite(dp).all()
    # First two post-end periods. Next native marker lies 4 s or 4.48 s later.
    # Three complete seconds before the current native marker and the following
    # second (if fully observed) serve as separate pre-defined reference data.
    windows=['first','second','pre3','pre2','pre1','on1']
    power=np.full((n,len(windows),6),np.nan)
    proxy=np.full((n,len(windows),3,4),np.nan)
    cov=np.full((n,len(windows),2,len(ROI),len(ROI)),np.nan,dtype='float32')
    for j,(offset,length) in enumerate([(0,1000),(1001,999),(-3000,1000),(-2000,1000),(-1000,1000),(0,1000)]):
        start=lat+(duration if j<2 else 0)+offset
        ok=(start>=0)&(start+length<=len(x))
        if j<2:ok[-1]=False
        if j>=2:ok &= (start+length<=lat+duration)
        if j<2:assert ok[:-1].all()
        if not ok.any():continue
        idx=start[ok,None]+np.arange(length)
        wave=lap[:,idx].transpose(1,0,2)
        power[ok,j]=spectrum(wave)
        eye=dp[:,idx].transpose(1,0,2)
        hz=np.fft.rfftfreq(length,1/1000)
        taper=np.hanning(length)
        with np.errstate(divide='ignore'):
            sp=np.abs(np.fft.rfft((eye-eye.mean(2,keepdims=True))*taper,axis=2))**2
            proxy[ok,j,:,0]=eye.mean(2);proxy[ok,j,:,1]=eye.std(2)
            for l,(lo,hi) in enumerate([(1,4),(30,90)],2):
                proxy[ok,j,:,l]=np.log(sp[:,:,(hz>=lo)&(hz<=hi)].sum(2))
        # Local EEG covariance for fixed 21-contact geometry checks.
        arr=x[idx[:,:,None],roi].transpose(0,2,1)
        arr=arr-arr.mean(1,keepdims=True)
        d=np.fft.rfft((arr-arr.mean(2,keepdims=True))*taper,axis=2)
        for k,(a,b) in enumerate([(8,30),(8,14)]):
            t=d[:,:,(hz>=a)&(hz<=b)]
            cov[ok,j,k]=(t@t.transpose(0,2,1).conj()).real/t.shape[-1]
    return dict(person=p,session=v,axis=dim,task=task,run=r,native_axis=na,native_task=nt,native_run=nr,
                target=y,attained=u,result=h,start=lat,duration=duration,slack=slack[0],windows=np.array(windows),
                power=power,proxy=proxy,cov=cov,roi=np.array(ROI),samples=len(x))

def download(args):
    folder,source=args
    p=int(source['name'][7:9])
    d=folder/f'P{p:02d}';d.mkdir(parents=True,exist_ok=True)
    failures=[]
    with RangeFile(source) as h,zipfile.ZipFile(h) as z:
        members=[info for info in z.infolist() if info.filename.endswith('.mat') and '_2D_' not in info.filename]
        print('start',p,len(members),flush=True)
        for info in members:
            name=Path(info.filename).stem
            m=re.fullmatch('Subject([0-9]+)_Session([0-9]+)_(LR|UD)_(MI|OSA|MIOSA)_R([0-9]+)',name)
            assert m and int(m[1])==p
            key=(p,int(m[2]),m[3],m[4],int(m[5]))
            cache=d/(name+'.npz');rec=d/(name+'.json')
            if cache.exists() and rec.exists():
                r=json.loads(rec.read_text());assert sha(cache.read_bytes())==r['cache_sha256'] and r['crc32']==info.CRC
                continue
            try:
                witness=folder.parent/'probe1d'/(name+'.mat')
                if witness.is_file():raw=witness.read_bytes()
                else:
                    h.fill_member(info)
                    raw=z.read(info)
                assert len(raw)==info.file_size and zipfile.crc32(raw)==info.CRC
                record=dict(name=info.filename,bytes=len(raw),publisher_zip_id=source['id'],sha256=sha(raw),crc32=info.CRC)
                vals=extract(raw,key)
                del raw
                staged=d/(name+'.building')
                with staged.open('wb') as f:np.savez_compressed(f,**vals)
                with np.load(staged) as q:
                    for k,v in vals.items():np.testing.assert_array_equal(q[k],v)
                staged.replace(cache)
                record['cache_sha256']=sha(cache.read_bytes())
                rec.write_text(json.dumps(record,indent=2)+'\n')
            except Exception as exc:
                line=traceback.extract_tb(exc.__traceback__)[-1]
                detail=str(exc).split('http')[0][:110] if isinstance(exc,(ValueError,IndexError,AssertionError,KeyError)) else ''
                print('failure',name,type(exc).__name__,line.lineno,detail,flush=True)
                failures.append(name)
                if len(failures)>=3:break
    print('finish',p,len(failures),flush=True)
    return failures

def manifest(folder,dest,s6=None):
    old={}
    if s6 is not None:
        with zipfile.ZipFile(s6) as z:
            index=pd.read_csv(io.BytesIO(z.read('output/FCheck/sources.csv')))
            data=pd.read_csv(io.BytesIO(z.read('output/FCheck/trials.csv.gz')),compression='gzip')
        previous={Path(r.member).name:r.sha256 for r in index.itertuples()}
        assert len(previous)==450
        old={k:d for k,d in data.groupby(['person','session','task','run'])}
        assert len(old)==450
    rows=[]
    for path in sorted(folder.glob('P*/*.npz')):
        info=json.loads(path.with_suffix('.json').read_bytes())
        assert sha(path.read_bytes())==info.pop('cache_sha256')
        assert Path(info['name']).stem==path.stem
        with np.load(path) as f:
            row={k:f[k].item() for k in ['person','session','axis','task','run','native_axis','native_task','native_run','slack']}
            if row['axis']=='LR' and old:
                g=old.pop((row['person'],row['session'],row['task'],row['run']))
                assert info['sha256']==previous.pop(path.stem+'.mat')
                for k,field in [('target','targetnumber'),('result','outcome'),('attained','targethitnumber'),('start','onset_sample'),('duration','duration_samples')]:
                    np.testing.assert_array_equal(f[k],g[field].fillna(0).to_numpy())
            row['trials']=len(f['target'])
            row['mismatch']=row['axis']!=row['native_axis'] or row['task']!=row['native_task']
            row['run_diff']=row['run']!=row['native_run']
            row['S6_verified']=row['axis']=='LR' and s6 is not None
            rows.append({**info,**row})
    assert not old and (s6 is None or not previous)
    logs=pd.DataFrame(rows)
    assert not logs.sha256.duplicated().any()
    dest.mkdir(exist_ok=True,parents=True)
    logs.to_csv(dest/'source.csv',index=False)
    audit=logs.groupby(['axis','task','session','slack']).agg(files=('name','size'),people=('person','nunique'),trials=('trials','sum'),
             mismatch=('mismatch','sum'),renumbered=('run_diff','sum'),S6_check=('S6_verified','sum'))
    audit.to_csv(dest/'clock.csv')
    print(audit.to_string())
    print('bytes',logs.bytes.sum(),'members',len(logs))
if __name__=='__main__':
    folder=Path(sys.argv[1]);folder.mkdir(exist_ok=True,parents=True)
    entries=json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files']
    ids=list(map(int,sys.argv[2:])) or list(range(1,26))
    with ProcessPoolExecutor(max_workers=3) as pool:
        errors=sum(pool.map(download,[(folder,e) for e in entries if int(e['name'][7:9]) in ids]),[])
    if errors:raise SystemExit(1)
