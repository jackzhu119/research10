"""S18. All-channel bitwise boundary checks on original public recordings.
The companion cache is local, independent of the mapping by target or result.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.io import loadmat
import argparse,json,tempfile,traceback,time
from stieger_eeg import assemble,rows,check,digest,download
# These are EEG-based confound monitors. They are not measured EOG or EMG.
DIPOLES=(('FP1','FP2'),('F7','F8'),('FPZ','FZ'))
NEIGHBORS=(('C3','C5','CP3','C1','FC3'),('C4','C6','CP4','C2','FC4'),
           ('P3','P5','P1','CP3','PO3'),('P4','P6','P2','CP4','PO4'),
           ('F3','F5','F1','AF3','FC3'),('F4','F6','F2','AF4','FC4'))
WINDOWS=[(0,1000),(1001,2000),(0,500),(1500,2000),(2000,3000),(3000,4000)]
ROI='FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6'.split()

def boundary(b):
    m={'within':0,'across':0,'within_equal':0,'across_equal':0,'unexpected_tail':0,'within_equal_1000':0,'across_equal_1000':0,'across_supported_1000':0,'version':2,
       'overlap_values':0,'scalp_channels':len(b.chaninfo.label)}
    flags=np.zeros(len(b.data),dtype=np.int8)
    for j,(r,s) in enumerate(zip(b.TrialData,b.TrialData[1:])):
        kind='within' if r.runnumber==s.runnumber else 'across'
        i=int(r.resultind)-1
        prev=b.data[j][:,i:]
        nxt=b.data[j+1][:,:1001]
        m[kind]+=1
        if prev.shape[1]!=(1001 if kind=='within' else 1000):m['unexpected_tail']+=1
        exact=prev.dtype==nxt.dtype and prev.shape==nxt.shape and prev.tobytes()==nxt.tobytes()
        m[kind+'_equal']+=int(exact)
        m[kind+'_equal_1000']+=int(prev.dtype==nxt.dtype and prev[:,:1000].tobytes()==nxt[:,:1000].tobytes())
        if kind=='across':m['across_supported_1000']+=int(prev.shape[1]>=1000)
        if kind=='within':
            m['overlap_values']+=int(prev.size)*int(exact)
            flags[j+1]=1 if exact else -1
    assert m['within']+m['across']==len(b.data)-1
    return m,flags

def spectrum(x):
    n=x.shape[-1]
    t=np.arange(n)
    basis=(.5-.5*np.cos(2*np.pi*t/(n-1)))[:,None]*np.exp(-2j*np.pi*t[:,None]*np.array([11.,12.,13.])/1000.)
    value=np.abs((x-x.mean(-1,keepdims=True))@basis)**2
    with np.errstate(divide='ignore'):
        return np.log(np.sum(value,axis=-1))

def projections(b,primary):
    labels=list(map(lambda s:str(s).upper(),b.chaninfo.label))
    idx=np.array([[labels.index(k) for k in s] for s in NEIGHBORS])
    dip=np.array([[labels.index(k) for k in s] for s in DIPOLES])
    roi=[labels.index(k) for k in ROI]
    n=len(b.data)
    e=np.empty((n,len(WINDOWS),6))
    monitors=np.empty((n,len(WINDOWS),3,4),dtype='float32')
    cov=np.empty((n,len(WINDOWS),2,len(ROI),len(ROI)),dtype='float32')
    def calc_cov(x):
        # One window at a time, local centering and common average, no padding.
        x=x-x.mean(1,keepdims=True)
        fft=np.fft.rfft((x-x.mean(-1,keepdims=True))*np.hanning(x.shape[-1]),axis=-1)
        hz=np.fft.rfftfreq(x.shape[-1],1/1000)
        def band(lo,hi):
            z=fft[:,:,(lo<=hz)&(hz<=hi)]
            return np.real(z@z.transpose(0,2,1).conj())/z.shape[-1]
        return np.stack([band(8,30),band(8,14)],axis=1)
    for j in range(0,n,16):
        sl=slice(j,min(j+16,n))
        raw=np.stack([s[:,:4000] for s in b.data[sl]]).astype(float)
        lap=raw[:,idx[:,0]]-raw[:,idx[:,1:]].mean(2)
        eye=raw[:,dip[:,0]]-raw[:,dip[:,1]]
        for w,(start,end) in enumerate(WINDOWS):
            e[sl,w]=spectrum(lap[:,:,start:end])
            cov[sl,w]=calc_cov(raw[:,roi,start:end])
            d=eye[:,:,start:end]
            u=d-d.mean(2,keepdims=True)
            fr=np.abs(np.fft.rfft(u*np.hanning(d.shape[-1]),axis=2))**2
            hz=np.fft.rfftfreq(d.shape[-1],1/1000)
            parts=[d.mean(2),d.std(2)]
            with np.errstate(divide='ignore'):
                parts.extend(np.log(fr[:,:,(hz>=l)&(hz<=r)].sum(2)) for l,r in [(1,4),(30,90)])
            monitors[sl,w]=np.stack(parts,axis=-1)
    ref=primary[:,:,:,0][:,[0,2,3]]
    est=e[:,[0,4,5]]
    np.testing.assert_allclose(ref,est,atol=1e-8,rtol=1e-8,equal_nan=True)
    gap=np.abs(est-ref)
    return dict(strict=e,monitors=monitors,cov=cov,roi=np.array(ROI)),float(np.nanmax(gap[np.isfinite(gap)]))

def reduce(work):
    dest,archives,pilot,p,v,meta=work
    base=dest/f'V{v:02d}'
    base.mkdir(parents=True,exist_ok=True)
    cache=base/f'S{p:02d}.npz';receipts=cache.with_suffix('.json')
    aux=base/f'S{p:02d}-audit.npz';ar=aux.with_suffix('.json')
    if aux.exists() and ar.exists() and json.loads(ar.read_bytes()).get('version')==2:
        record=json.loads(ar.read_bytes())
        assert digest(aux)==record['aux_sha256']
        assert check(cache,receipts,meta)['sha256_original']==record['sha256_original']
        return True
    for step in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                rawdir=pilot if pilot and (pilot/meta['name']).is_file() else Path(tmp)
                raw,h=download(rawdir,meta)
                b=loadmat(raw,squeeze_me=True,struct_as_record=False,variable_names=['BCI'])['BCI']
                summary,flags=boundary(b)
                if cache.exists() and receipts.exists():
                    rec=check(cache,receipts,meta)
                    assert rec['sha256_original']==h
                    with np.load(cache) as f:power=f['power']
                else:
                    a,invalid=assemble(raw,meta,archives,loaded=b)
                    power=a['power']
                    staged=Path(tmp)/'cache.npz'
                    np.savez_compressed(staged,**a)
                    rec=dict(name=meta['name'],publisher_md5=meta['md5'],bytes=meta['size'],sha256_original=h,
                        trialdata_compared=archives is not None,sha256_cache=digest(staged),trials=len(a['keys']),
                        raw_nonfinite_trials=invalid,missing_central_powers=int(np.isnan(power[:,:,:2]).sum()),
                        flagged_central_laplacian=bool(a['noisy'][:2].any()),attempt=step+1)
                    with np.load(staged) as f:
                        for key,value in a.items():np.testing.assert_array_equal(f[key],value)
                    staged.replace(cache)
                    receipts.write_text(json.dumps(rec,indent=2)+'\n')
                q,err=projections(b,power)
                target=Path(tmp)/'audit.npz'
                np.savez_compressed(target,**q,overlap=flags)
                with np.load(target) as f:
                    for key,value in q.items():np.testing.assert_array_equal(f[key],value)
                target.replace(aux)
                obj=dict(name=meta['name'],sha256_original=h,aux_sha256=digest(aux),max_abs_logpower_error=err,**summary)
                ar.write_text(json.dumps(obj,indent=2)+'\n')
                return True
        except Exception as exc:
            pos=traceback.extract_tb(exc.__traceback__)[-1]
            print('failure',p,v,type(exc).__name__,Path(pos.filename).name,pos.lineno,flush=True)
            if isinstance(exc,(KeyError,AssertionError,IndexError)) or isinstance(exc,ValueError) and 'HTTP' not in str(exc):
                print(str(exc).split('http')[0][:160],flush=True)
                break
            if step<2:time.sleep(3*2**step)
    return False
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('visits',type=int,nargs='+')
    ap.add_argument('--pilot',type=Path)
    ap.add_argument('--archives',type=Path)
    ap.add_argument('--people',nargs='+',type=int)
    ap.add_argument('--jobs',default=2,type=int)
    a=ap.parse_args()
    assert __debug__ and 1<=a.jobs<=3
    rr=rows()
    jobs=[(a.dest,a.archives,a.pilot,p,v,rr[p,v]) for v in a.visits for p in (a.people or range(1,63)) if (p,v) in rr]
    start=time.monotonic();ok=0
    assert jobs
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for j,s in enumerate(pool.map(reduce,jobs),1):
            ok+=int(s)
            if j%5==0 or j==len(jobs):print('complete',j,len(jobs),ok,'elapsed',round(time.monotonic()-start),flush=True)
    if ok!=len(jobs):raise SystemExit(1)
if __name__=='__main__':run()
