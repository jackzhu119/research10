"""Generate local recording summaries solely from public Stieger v1 originals.

Optional independent historical TrialData archives are used for cross-checks.
Stores no demographics or unreduced recordings. Exact 40 ms coordinate knots
come directly from the same native MAT, bypassing the historical cursor packs.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, argparse, time, tempfile, traceback
import numpy as np
import pandas as pd
from scipy.io import loadmat
from stieger_eeg import assemble,digest,download,rows
from overlap import boundary,projections,ROI
from forenzo_source import PADS
from rekernel import windows,independent
from reconstruct import FIRST,LAST

def position(b,keys):
    ans=np.full((len(keys),152,2),np.nan)
    for r,sx,sy in zip(keys,b.positionx,b.positiony,strict=True):
        n=r[6]//40
        assert r[6]==40*n and 0<n<=151
        # Trial-specific resultind is a MATLAB index. Include the origin.
        ix=4000+np.r_[0,np.arange(n)*40+39]
        ans[r[0],:len(ix),0]=sx[ix]
        ans[r[0],:len(ix),1]=sy[ix]
    return ans

def posterior(b,keys):
    ids=np.where(keys[:,1]==3)[0]
    k=keys[ids]
    sensors=list(PADS)[2:]
    labels=[str(s).upper() for s in b.chaninfo.label]
    base=[labels.index(k) for k in sensors]
    neighbors=[[labels.index(t) for t in PADS[k].split()] for k in sensors]
    x=np.full((len(ids),4,4001+max(k[:,6])),np.nan,dtype='float32')
    for row,(i,duration) in enumerate(k[:,[0,6]]):
        n=4001+duration
        raw=np.array(b.data[i][:,:n],dtype=float)
        x[row,:,:n]=raw[base]-raw[neighbors].mean(1)
    pow=np.concatenate([windows(k,x[:,a:a+2],1,FIRST,LAST) for a in (0,2)],axis=-1)
    return dict(keys=k,sensors=np.array(sensors),power=pow,first=FIRST,last=LAST)

def feedback_cov(b,keys):
    labels=[str(s).upper() for s in b.chaninfo.label]
    roi=[labels.index(k) for k in ROI]
    ans=np.full((len(keys),2,len(roi),len(roi)),np.nan,dtype=np.float32)
    for i in np.flatnonzero(keys[:,6]>=1000):
        r=np.asarray(b.data[i][roi,4000:5000],dtype=float)
        r-=r.mean(0,keepdims=True)
        r-=r.mean(1,keepdims=True)
        z=np.fft.rfft(r*np.hanning(1000),axis=1)
        for j,h in enumerate((30,14)):
            sig=z[:,8:h+1]
            ans[i,j]=(sig@sig.conj().T).real/sig.shape[1]
    return ans

def persist(path,tmp,label,arrays):
    f=tmp/(label+'.npz')
    np.savez_compressed(f,**arrays)
    with np.load(f) as t:
        for k,v in arrays.items():np.testing.assert_array_equal(t[k],v)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        # Same arrays may have different compression container timestamps.
        with np.load(path) as old:
            for k,v in arrays.items():np.testing.assert_array_equal(old[k],v)
    else:f.replace(path)
    return digest(path)

def paths(base,p,v):
    name=f'V{v:02d}/S{p:02d}.npz'
    return {k:base/k/name for k in ['spectral','knots','posterior','compact']}

def collect(job):
    base,archives,pilot,p,v,meta=job
    ps=paths(base,p,v)
    rec=ps['compact'].with_suffix('.json')
    if rec.exists():
        q=json.loads(rec.read_text())
        assert q['name']==meta['name'] and q['publisher_md5']==meta['md5']
        for k,f in ps.items():assert digest(f)==q['derivatives'][k]
        if archives is not None:assert q['trialdata_compared']
        return q
    with tempfile.TemporaryDirectory(dir=base) as temp:
        tmp=Path(temp)
        root=pilot if pilot and (pilot/meta['name']).exists() else tmp
        raw,h=download(root,meta)
        b=loadmat(raw,squeeze_me=True,struct_as_record=False,variable_names=['BCI'])['BCI']
        assert len(b.TrialData)==meta['trials']
        result,invalid=assemble(raw,meta,archives,loaded=b)
        if root==tmp:raw.unlink()
        k=result['keys'];idx=k[:,1]==3
        assert len(np.unique(k[:,2]))==18 and idx.sum()==150
        xy=position(b,k)
        eye,flags=boundary(b)
        monitor,err=projections(b,result['power'])
        lap=result.pop('lap')
        rawpow=windows(k,lap,1,FIRST,LAST)
        assert len(k)==len(rawpow)
        truth=independent(lap[0,0,3880:4040],1)
        estimated=rawpow[0,1-FIRST,0]
        np.testing.assert_allclose(estimated,truth,rtol=1e-8,atol=1e-10)
        posterior_data=posterior(b,k)
        keep=np.arange(FIRST,LAST+1)[None,:]<=k[:,6,None]//40
        assert np.isnan(rawpow[~keep]).all() and np.isnan(posterior_data['power'][~keep[idx]]).all()
        bad=np.any((~np.isfinite(rawpow))&keep[...,None],axis=(1,2))
        pbad=np.any((~np.isfinite(posterior_data['power']))&keep[idx,:,None],axis=(1,2))
        # Store symmetric covariance matrices once, preserving the exact upper triangle.
        c=np.concatenate([monitor.pop('cov'),feedback_cov(b,k)[:,None]],axis=1)
        assert np.allclose(c,c.swapaxes(-1,-2),equal_nan=True)
        a,d=np.triu_indices(c.shape[-1])
        monitor['cov_upper']=c[...,a,d]
        del result['grid']
        values={'spectral':dict(keys=k,power=rawpow,first=FIRST,last=LAST),
                'knots':dict(keys=k,points=xy),'posterior':posterior_data,
                'compact':dict(**result,**monitor,overlap=flags)}
        hashes={key:persist(ps[key],tmp,key,data) for key,data in values.items()}
        info=dict(name=meta['name'],visit=v,bytes=meta['size'],publisher_md5=meta['md5'],sha256_original=h,
                  trials=len(k),steps=int(k[:,6].sum()//40),trialdata_compared=archives is not None,raw_nonfinite=invalid,
                  nonfinite_central=int(bad.sum()),nonfinite_posterior=int(pbad.sum()),missing_joint_2D_knots=int(
                     sum(np.isnan(z[1:1+t//40]).any(axis=1).sum() for z,t in zip(xy[idx],k[idx,6]))),
                  max_abs_logpower_error=err,burg_witness_relerr=float(abs(estimated-truth)/truth),**eye,derivatives=hashes)
        stage=tmp/'record.json';stage.write_text(json.dumps(info,indent=2)+'\n');stage.replace(rec)
        return info

def guarded(job):
    try:return collect(job)
    except Exception as exc:
        frame=traceback.extract_tb(exc.__traceback__)[-1]
        print('failure',job[-1]['name'],type(exc).__name__,Path(frame.filename).name,frame.lineno,str(exc).split('http')[0][:220],flush=True)
        return None

def run():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('visits',type=int,nargs='+')
    p.add_argument('--people',type=int,nargs='+')
    p.add_argument('--archives',type=Path)
    p.add_argument('--pilot',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    args=p.parse_args()
    assert __debug__ and 1<=args.jobs<=3
    args.base.mkdir(exist_ok=True,parents=True)
    jobs=[(args.base,args.archives,args.pilot,s,v,meta) for (s,v),meta in rows().items()
          if v in args.visits and (not args.people or s in args.people)]
    assert jobs
    start=time.monotonic()
    done=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for n,r in enumerate(pool.map(guarded,jobs),1):
            if r is not None:done.append(r)
            if n%10==0 or n==len(jobs):print('progress',n,len(jobs),len(done),round(time.monotonic()-start),flush=True)
    if len(done)!=len(jobs):raise SystemExit(1)
    out=pd.DataFrame(done).drop(columns='derivatives')
    assert out.sha256_original.nunique()==len(out)
    args.output.mkdir(exist_ok=True,parents=True)
    out.to_csv(args.output/'source.csv',index=False)
    agg=out.groupby('visit').agg(files=('name','size'),trials=('trials','sum'),bytes=('bytes','sum'),steps=('steps','sum'),
        original_trials_checked=('trialdata_compared','sum'),within=('within','sum'),equal=('within_equal','sum'),across=('across','sum'),
        across_equal_1000=('across_equal_1000','sum'),raw_nonfinite=('raw_nonfinite','sum'),central=('nonfinite_central','sum'),
        posterior=('nonfinite_posterior','sum'),missing_xy=('missing_joint_2D_knots','sum'),max_window_error=('max_abs_logpower_error','max'),
        max_burg_relative_error=('burg_witness_relerr','max'))
    agg.to_csv(args.output/'checks.csv')
    print(agg.to_string())

if __name__=='__main__':run()
