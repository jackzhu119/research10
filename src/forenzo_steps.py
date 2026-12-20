"""S27 publisher replay cache. No endpoint agreement calculated during extraction.
Original waveforms remain local. Verify every source against the S12/S20 passes.
"""
import argparse, csv, io, json, re, traceback, zipfile, time
import requests
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from forenzo_source import RangeFile, PADS, ints, sha, string
from rekernel import burg, independent, verify
from reconstruct import FIRST

ROOT=Path(__file__).resolve().parents[1]
class RecoverableRangeFile(RangeFile):
    """Retry a remote interruption in place, never an integrity failure."""
    def retrieve(self,start,end):
        for attempt in range(7):
            try:
                return super().retrieve(start,end)
            except (ValueError,requests.RequestException) as exc:
                if isinstance(exc,ValueError) and str(exc) not in ('HTTP 502','HTTP 503','HTTP 504','rate limited'):raise
                if attempt==6:raise
                self.client.close()
                self.client=requests.Session()
                delay=min(120,30*2**attempt)
                print('temporary network error',self.meta['name'],type(exc).__name__,'retry after',delay,flush=True)
                time.sleep(delay)

def manifest():
    rows={}
    for path,k,n,crc in [('S12/source.csv','source','n','crc'),('S20/forenzo/source.csv','name','trials','crc32')]:
        with (ROOT/'results'/path).open() as f:
            for r in csv.DictReader(f):
                assert r[k] not in rows
                rows[r[k]]=dict(source=r[k],n=int(r[n]),crc=int(r[crc]),bytes=int(r['bytes']),sha256=r['sha256'],
                                native_task=r['native_task'],native_run=int(r['native_run']))
    assert len(rows)==2025
    return rows

def extract(raw,ref,path):
    """Use independent weighted projection and an independent DFT/FFT audit."""
    name=Path(ref['source']).stem
    mt=re.fullmatch(r'Subject([0-9]+)_Session([0-9]+)_(LR|UD|2D)_(MI|OSA|MIOSA|MIOSA1|MIOSA2)_R([0-9]+)',name)
    assert mt
    person,session,axis,task,run=int(mt[1]),int(mt[2]),mt[3],mt[4],int(mt[5])
    is2=axis=='2D'
    old=path/('forenzo' if is2 else 'oneD')/f'P{person:02d}'/(name+'.npz')
    cache=json.loads(old.with_suffix('.json').read_text())
    assert cache['cache_sha256']==sha(old.read_bytes())
    assert cache['mat_sha256' if is2 else 'sha256']==ref['sha256']
    assert ref['bytes']==len(raw) and sha(raw)==ref['sha256'] and zipfile.crc32(raw)==ref['crc']
    with h5py.File(io.BytesIO(raw)) as q,np.load(old) as prior:
        e=q['eeg']
        read=lambda k:e[k][()].reshape(-1)
        cell=lambda k:[q[z][()].reshape(-1) for z in read(k)]
        num=lambda k:int(string(read(k))) if e[k].attrs.get('MATLAB_class')==b'char' else int(read(k).item())
        assert num('fs')==1000 and num('subject')==person and num('session')==session
        assert string(read('task'))==ref['native_task'] and string(read('axis'))==axis
        assert int(string(read('run')).lstrip('R'))==ref['native_run']
        assert all(string(k)=='TrialStart' for k in cell('event/type'))
        start=ints([t.item() for t in cell('event/latency')])-1
        dur=ints([t.item() for t in cell('event/duration')])
        y,u,h=[ints(read(k)) for k in ['targets','results','outcome']]
        assert len(start)==len(dur)==len(y)==len(u)==ref['n']
        assert np.all(dur%40==0) and np.all(start%40==0)
        assert np.all(dur>0)
        slack=np.diff(start)-dur[:-1]
        assert (slack==(4000 if is2 or task=='MI' else 4480)).all()
        assert np.array_equal(h,np.where(u==0,0,np.where(y==u,1,-1)))
        np.testing.assert_array_equal(start,prior['latency']-1 if is2 else prior['start'])
        np.testing.assert_array_equal(dur,prior['duration'])
        np.testing.assert_array_equal(y,prior['Y' if is2 else 'target'])
        np.testing.assert_array_equal(u,prior['U' if is2 else 'attained'])
        labels=[string(t).upper() for t in cell('labels')]
        assert len(set(labels))==len(labels)==64
        m=np.zeros((6,68))
        for i,(sensor,others) in enumerate(PADS.items()):
            m[i,labels.index(sensor)]=1.
            m[i,[labels.index(k) for k in others.split()]]=-.25
        assert np.all(m.sum(1)==0) and np.all((m!=0).sum(1)==5)
        data=e['data'][()]
        assert data.shape==(len(read('times')),68) and start[-1]+dur[-1]<=len(data)
        lap=np.ascontiguousarray(m[:,:64]@data[:,:64].T)
        del data
        assert np.isfinite(lap).all()
        oldpow=prior['power']
    errors=[];values=0
    periods=[(-1000,1000),(0,1000)] if is2 else [(0,1000),(1001,999)]
    for w,(offset,length) in enumerate(periods):
        s=start+offset+(0 if is2 else dur)
        valid=(s>=0)&(s+length<=lap.shape[1])
        if is2:valid &= s+length<=start+dur
        else:valid[-1]=False
        wave=lap[:(6 if is2 else 4),s[valid,None]+np.arange(length)].transpose(1,0,2)
        wave=(wave-wave.mean(2,keepdims=True))*np.hanning(length)
        if is2:
            basis=np.exp((-2j*np.pi/1000)*np.arange(length)[:,None]*np.arange(11,14))
            val=np.sum(np.abs(wave@basis)**2,axis=2)
            expect=np.log(oldpow[:,w,:6,0])
        else:
            # 999 samples in the second period. Evaluate exact integer Hz.
            if length==1000:
                val=np.sum(np.abs(np.fft.rfft(wave,axis=2)[:,:,11:14])**2,axis=2)
            else:
                z=np.fft.rfft(wave,n=1000,axis=2)
                val=(abs(z[:,:,11:14])**2).sum(2)
            expect=oldpow[:,w,:4]
        assert np.isnan(expect[~valid]).all()
        np.testing.assert_allclose(np.log(val),expect[valid],rtol=0,atol=1.e-8)
        errors.append(np.max(abs(np.log(val)-expect[valid]),initial=0.))
        values+=val.size
    counts=dur//40
    steps=np.arange(FIRST,counts.max()+1)
    support=steps[None,:]<=counts[:,None]
    j,k=np.where(support)
    left=start[j]+40*steps[k]-160
    assert left.min()>=0 and np.all(left+160<=start[j]+dur[j])
    loc=left[:,None]+lap.shape[1]*np.arange(6)
    wave=np.ascontiguousarray(lap,dtype=np.float32)
    power=np.full((len(start),len(steps),6),np.nan)
    power[j,k]=burg(wave,loc,1)
    assert np.all(np.isfinite(power[support])&(power[support]>0))
    # One raw 160-sample witness per member, cycling through all sensors.
    ch=(person+session+run)%6
    witness=independent(wave[ch,start[0]-120:start[0]+40],1)
    estimate=power[0,1-FIRST,ch]
    np.testing.assert_allclose(estimate,witness,atol=1e-10,rtol=1e-8)
    details=dict(person=person,session=session,axis=axis,task=task,run=run)
    receipt=dict(**ref,**details,steps=counts.sum().item(),slack=int(slack[0]),logpower_checks=values,
                 max_abs_logpower_error=float(max(errors)),burg_relerr=float(abs(witness-estimate)/witness))
    return dict(**details,native_run=ref['native_run'],native_task=ref['native_task'],command=y,edge=u,
                start=start,duration=dur,first=FIRST,power=power,channels=np.array(list(PADS))),receipt

def one(job):
    base,source=job
    pid=int(source['name'][7:9])
    dest=base/'ferspec'/f'P{pid:02d}'
    dest.mkdir(exist_ok=True,parents=True)
    refs=manifest()
    failures=[]
    with RecoverableRangeFile(source) as h,zipfile.ZipFile(h) as z:
        info=[item for item in z.infolist() if item.filename.endswith('.mat')]
        assert len(info)==81
        for r in info:
            ref=refs[r.filename]
            stem=Path(r.filename).stem
            target=dest/(stem+'.npz');report=target.with_suffix('.json')
            assert ref['crc']==r.CRC and ref['bytes']==r.file_size
            if report.is_file() and target.is_file():
                saved=json.loads(report.read_text())
                assert saved['sha256']==ref['sha256'] and saved['derived']==sha(target.read_bytes())
                continue
            try:
                local=base/('inspection' if '_2D_' in stem else 'probe1d')/(stem+'.mat')
                if local.exists():raw=local.read_bytes()
                else:
                    h.fill_member(r)
                    raw=z.read(r)
                vals,audit=extract(raw,ref,base)
                del raw
                temp=target.with_suffix('.partial')
                with temp.open('wb') as fp:np.savez_compressed(fp,**vals)
                with np.load(temp) as q:
                    for k,v in vals.items():np.testing.assert_array_equal(v,q[k])
                temp.replace(target)
                audit['derived']=sha(target.read_bytes())
                report.write_text(json.dumps(audit,indent=2)+'\n')
            except Exception as exc:
                line=traceback.extract_tb(exc.__traceback__)[-1]
                print(stem,Path(line.filename).name,line.lineno,type(exc).__name__,str(exc).split('http')[0][:150],flush=True)
                failures.append(stem)
                if len(failures)>=3:break
        print('done',pid,'failed',len(failures),'bytes',h.down,flush=True)
    return failures

def collect(base,dest):
    refs=manifest();reports=[]
    for f in sorted((base/'ferspec').glob('P??/*.json')):
        r=json.loads(f.read_text())
        assert r.pop('derived')==sha(f.with_suffix('.npz').read_bytes())
        assert all(r[k]==v for k,v in refs.pop(r['source']).items())
        reports.append(r)
    assert not refs and len(reports)==2025
    d=pd.DataFrame(reports)
    assert d.n.sum()==50619
    dest.mkdir(exist_ok=True,parents=True)
    d.to_csv(dest/'source.csv',index=False)
    a=d.groupby(['axis','task','slack']).agg(files=('source','size'),trials=('n','sum'),bytes=('bytes','sum'),steps=('steps','sum'),
        dft_checks=('logpower_checks','sum'),max_dft_error=('max_abs_logpower_error','max'),max_burg_error=('burg_relerr','max'))
    a.to_csv(dest/'checks.csv')
    print(a.to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--ids',type=int,nargs='+')
    parser.add_argument('--witnesses',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    a=parser.parse_args()
    assert __debug__ and 1<=a.jobs<=4
    if a.witnesses:
        verify()
        refs=manifest()
        files=sorted(a.base.glob('inspection/*.mat'))+sorted(a.base.glob('probe1d/*.mat'))
        assert files
        r=[extract(f.read_bytes(),refs['publicData/'+f.name],a.base)[1] for f in files]
        print('witness members',len(r),'checked',sum(i['logpower_checks'] for i in r),'max error',max(i['max_abs_logpower_error'] for i in r))
    else:
        if not a.verify_only:
            sources=json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files']
            jobs=[(a.base,s) for s in sources if not a.ids or int(s['name'][7:9]) in a.ids]
            with ProcessPoolExecutor(max_workers=a.jobs) as pool:
                failed=sum(pool.map(one,jobs),[])
            if failed:raise SystemExit(1)
        if not a.ids:collect(a.base,a.dest)
