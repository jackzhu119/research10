"""S72. Reusable, hash-checked, outcome-independent signal representations."""
import argparse,io,json,tempfile,traceback,zipfile,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import h5py
from scipy.io import loadmat
from public_files import rows,download,ROOT
from scalp import PRE
from forenzo_source import RecoverableRangeFile,PADS,ints,sha,string
from external_eeg import meta,montage
from stieger_eeg import digest
from rekernel import burg,independent,verify

def location(base,ds,name):
    return base/'repr'/ds/(Path(name).stem+'.npz')

def cache(f,h):
    if f.exists() and f.with_suffix('.json').exists():
        r=json.loads(f.with_suffix('.json').read_text())
        if r.get('version')!=2:return None
        assert r['sha256']==h and r['derived']==digest(f)
        return r

def prior(f,h):
    info=json.loads(f.with_suffix('.json').read_text())
    assert info['sha256']==h and info['derived']==digest(f)

def matrix(names,count):
    w=np.zeros((count,len(names)))
    for i,(site,other) in enumerate(list(PADS.items())[:count]):
        w[i,names.index(site)]=1.
        w[i,[names.index(s) for s in other.split()]]=-.25
    return w

def extended_raw(signal):
    # Verification by the direct equations rather than the stable identity.
    f=b=np.asarray(signal,np.longdouble)
    energy=np.mean(f**2)
    co=np.ones(1,dtype=np.longdouble)
    for _ in range(16):
        u,v=f[1:],b[:-1]
        k=-2*(u@v)/(u@u+v@v)
        f,b=u+k*v,v+k*u
        co=np.r_[co,np.longdouble(0)]+k*np.r_[np.longdouble(0),co[::-1]]
        energy*=1-k*k
    h=np.linspace(10.6,13.4,15,dtype=np.longdouble)
    phi=np.exp((-2j*np.longdouble(np.pi)/1000)*h)
    q=np.array([abs(np.sum(co*a**np.arange(17)))**2 for a in phi],dtype=np.longdouble)
    return float(np.mean(energy/q)*np.longdouble(6)/1000)

def calculate(wave,start,n,ref,missing=0):
    z=np.ascontiguousarray(wave,dtype='f')
    c=len(z);assert c in (2,6) and z.ndim==2 and len(start)==len(n)
    t=np.maximum(0,n-missing)
    row=np.repeat(np.arange(len(n)),t)
    step=np.arange(len(row))-np.repeat(np.r_[0,t.cumsum()[:-1]],t)+1+missing
    pos=start[row]+40*step-160
    sites=np.arange(c)*z.shape[1]
    before=(start[:,None,None]+40*PRE-160).reshape(-1) if missing==0 else np.empty(0,dtype=int)
    left=np.r_[pos,before]
    assert left.min()>=0 and left.max()+160<=z.shape[1]
    ix=left[:,None]+sites
    power=np.stack([burg(z,ix,m) for m in (3,1,2)],axis=1)
    assert np.isfinite(power).all() and (power>0).all()
    match=ref[row,step-(4 if missing else -96),:c]
    if not missing:
        match=np.concatenate([match,ref[:,PRE+96,:c].reshape(-1,c)])
    assert np.isfinite(match).all()
    err=np.max(abs(power[:,1]/match-1))
    assert err<1e-6,err
    cross=[]
    for i in range(3):
        j=(i*len(left))//3
        segment=z[i%c,left[j]:left[j]+160]
        a=independent(segment,i) if i else extended_raw(segment)
        cross.append(abs(power[j,i,i%c]/a-1))
    assert max(cross)<1.e-7,cross
    compact=power.astype('f')
    quant=abs(compact/power-1).max()
    assert quant<1.e-6
    steps=compact[:len(pos)]
    if not missing:
        pre=power[len(pos):].reshape(len(n),3,18,3,c)
        # Average amplitude and average power cannot be interchanged.
        before=np.stack([np.sqrt(pre).mean(axis=2),pre.mean(axis=2)],axis=2).astype('f')
    else:before=np.empty((len(n),0,2,3,c),dtype='f')
    arrays=dict(steps=steps,pre=before,n=n,missing=missing,sites=np.array(list(PADS)[:c]))
    metrics=dict(n=int(len(n)),updates=int(t.sum()),features=int(power.size),compared=int(match.size),
              mean_error=float(err),independent_error=float(max(cross)),rounding=float(quant))
    return arrays,metrics

def write(base,ds,name,h,size,stream,derivation):
    f=location(base,ds,name);f.parent.mkdir(exist_ok=True,parents=True)
    values,info=stream
    stage=f.with_suffix('.new')
    with stage.open('wb') as a:np.savez_compressed(a,**values)
    with np.load(stage) as q:
        for k,v in values.items():np.testing.assert_array_equal(q[k],v)
    stage.replace(f)
    r=dict(version=2,dataset=ds,source=name,sha256=h,bytes=int(size),source_type=derivation,**info,derived=digest(f))
    rec=f.with_suffix('.json')
    stage.write_text(json.dumps(r,indent=1)+'\n')
    stage.replace(rec)
    return r

def stieger(job):
    base,tmp,p,v=job
    meta=rows()[p,v];name=meta['name']
    f=Path(f'V{v:02d}/S{p:02d}.npz')
    path=base/('central' if v>4 else 'compact')/f
    previous=json.loads(path.with_suffix('.json').read_text())
    h=previous['sha256_original']
    assert previous['bytes']==meta['size'] and previous['publisher_md5']==meta['md5']
    if a:=cache(location(base,'Stieger',name),h):return [a]
    with np.load(base/'spectral'/f) as q:
        keys=q['keys'];ref=q['power']
        assert q['first']==-96
    n=keys[:,6]//40
    assert np.array_equal(n*40,keys[:,6])
    if v<=4:
        assert previous['derivatives']['spectral']==digest(base/'spectral'/f)
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            raw,check=download(Path(d),meta)
            assert check==h
            b=loadmat(raw,variable_names=['BCI'],squeeze_me=True,struct_as_record=False)['BCI']
        assert b.SRATE==1000 and len(b.data)==len(keys)
        w=matrix([str(t).upper() for t in b.chaninfo.label],2)
        start=np.r_[0,np.cumsum(4000+40*n)[:-1]]+4000
        wave=np.empty((2,int((4000+40*n).sum())),dtype='f')
        for i,tr in enumerate(b.TrialData):
            assert tr.resultind==4001+40*n[i] and tr.runnumber==keys[i,2] and tr.targetnumber==keys[i,4]
            wave[:,start[i]-4000:start[i]+40*n[i]]=w@np.asarray(b.data[i][:,:4000+40*n[i]],float)
        del b
        kind='original'
    else:
        assert previous['sha256_cache']==digest(path)
        with np.load(path) as q:
            np.testing.assert_array_equal(q['keys'],keys)
            lap=q['lap']
        wave=lap.transpose(1,0,2).reshape(2,-1)
        start=np.arange(len(n))*lap.shape[-1]+4000
        kind='verified_laplacian'
    return [write(base,'Stieger',name,h,meta['size'],calculate(wave,start,n,ref),kind)]

def kim(job):
    base,tmp,r,entry,labels=job
    name=r['source'];h=r['sha256']
    if a:=cache(location(base,'Kim',name),h):return [a]
    f=base/'kim'/Path(name).with_suffix('.npz').name
    prior(f,h)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        raw,check=download(Path(d),entry)
        assert check==h and entry['md5']==r['md5']
        b=loadmat(raw,variable_names=['BCI'],squeeze_me=True,struct_as_record=False)['BCI']
    w=matrix(labels,2)
    with np.load(f) as q:
        assert q['first']==-96
        n=q['duration']//40;ref=q['power']
    start=np.r_[0,np.cumsum(4000+40*n)[:-1]]+4000
    wave=np.empty((2,int((4000+40*n).sum())),dtype='f')
    assert len(n)==len(b.data) and b.srate==1000
    for i,x in enumerate(b.data):
        assert x.shape==(62,40*n[i]+5000)
        wave[:,start[i]-4000:start[i]+n[i]*40]=w@np.asarray(x[:,:4000+n[i]*40],float)
    del b
    return [write(base,'Kim',name,h,r['bytes'],calculate(wave,start,n,ref),'original')]

def wang(job):
    base,r=job
    name=r['source'];h=r['sha256']
    if a:=cache(location(base,'Wang',name),h):return [a]
    f=base/'wang_full'/Path(name).with_suffix('.npz').name
    other=base/'wang'/f.name
    prior(f,h);prior(other,h)
    with np.load(f) as q,np.load(other) as z:
        assert z['first']==4
        n=q['n'];start=np.r_[0,40*n.cumsum()[:-1]]
        assert np.array_equal(z['duration'],n*40)
        wave=q['central'].T
        assert wave.shape==(2,n.sum()*40)
        val=calculate(wave,start,n,z['power'],3)
    return [write(base,'Wang',name,h,r['bytes'],val,'verified_laplacian')]

def fer(job):
    base,item,refs=job
    out=[]
    pending=[]
    for r in refs:
        if a:=cache(location(base,'Forenzo',r['source']),r['sha256']):out.append(a)
        else:pending.append(r)
    if not pending:return out
    with RecoverableRangeFile(item) as source,zipfile.ZipFile(source) as z:
        for r in pending:
            name=r['source'];h=r['sha256']
            zi=z.getinfo(name)
            source.fill_member(zi)
            raw=z.read(zi)
            assert len(raw)==r['bytes'] and sha(raw)==h and zipfile.crc32(raw)==r['crc']
            f=base/'ferspec'/('P%02d'%r['person'])/Path(name).with_suffix('.npz').name
            prior(f,h)
            with np.load(f) as q,h5py.File(io.BytesIO(raw)) as native:
                e=native['eeg']
                assert q['first']==-96 and string(e['axis'][()])==r['axis']
                names=[string(native[k][()]).upper() for k in e['labels'][()].ravel()]
                w=matrix(names,6)
                data=e['data'][()]
                assert data.shape[1]==68 and len(names)==64
                wave=np.ascontiguousarray(w@np.asarray(data[:,:64].T,float),dtype='f')
                del data
                start=q['start'];n=q['duration']//40
                latency=ints([native[k][()].item() for k in e['event/latency'][()].ravel()])-1
                np.testing.assert_array_equal(start,latency)
                val=calculate(wave,start,n,q['power'])
            out.append(write(base,'Forenzo',name,h,len(raw),val,'original'))
            del raw
    return out

def jobs(base,tmp,selected,pilot):
    if 'Wang' in selected:
        t=pd.read_csv(ROOT/'results/S31/source/wang.csv')
        for r in t[t.axis!='fixed'].to_dict('records'):
            if not pilot or (r['person']==1 and r['run']==1 and r['visit'] in [1,3,4]):yield wang,(base,r)
    if 'Forenzo' in selected:
        t=pd.read_csv(ROOT/'results/S27/source.csv')
        for entry in json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files']:
            if not entry['name'].endswith('.zip'):continue
            p=int(entry['name'][7:9])
            if pilot and p!=1:continue
            d=t[t.person==p]
            if pilot:d=d.groupby(['axis','task']).head(1)
            yield fer,(base,entry,d.to_dict('records'))
    if 'Kim' in selected:
        labels=montage(base)
        files={r['name']:r for r in meta('kim_v5')}
        t=pd.read_csv(ROOT/'results/S31/source/kim.csv')
        for r in t.to_dict('records'):
            if not pilot or (r['person'],r['visit'])==(1,1):yield kim,(base,tmp,r,files[r['source']],labels)
    if 'Stieger' in selected:
        for p,v in sorted(rows(),key=lambda x:(x[1],x[0])):
            if not pilot or (p==1 and v in [1,5]):yield stieger,(base,tmp,p,v)

def execute(job):
    f,args=job
    try:return f(args)
    except Exception as err:
        print('failed',f.__name__,type(err).__name__,str(err).split('http')[0][:120],flush=True)
        for frame in traceback.extract_tb(err.__traceback__)[-4:]:print(Path(frame.filename).name,frame.lineno,flush=True)
        raise

def run(base,dest,tmp,n,selected,pilot):
    assert __debug__ and 1<=n<=4
    verify()
    tmp.mkdir(exist_ok=True,parents=True)
    tasks=list(jobs(base,tmp,selected,pilot));start=time.monotonic()
    out=[]
    with ProcessPoolExecutor(max_workers=n) as pool:
        for i,ans in enumerate(pool.map(execute,tasks),1):
            out+=ans
            if i%100==0 or i==len(tasks):print('batches',i,len(tasks),'files',len(out),'elapsed',round(time.monotonic()-start),flush=True)
    d=pd.DataFrame(out)
    assert d.sha256.nunique()==len(d)
    g=d.groupby('dataset').agg(files=('source','size'),bytes=('bytes','sum'),trials=('n','sum'),updates=('updates','sum'),
          powers=('features','sum'),compared=('compared','sum'),mean_error=('mean_error','max'),witness=('independent_error','max'),rounding=('rounding','max'))
    print(g.to_string())
    if not pilot:
        expected={'Wang':332,'Stieger':598,'Kim':71,'Forenzo':2025}
        assert g.files.to_dict()=={k:expected[k] for k in selected}
        dest.mkdir(parents=True,exist_ok=True)
        for ds,v in d.groupby('dataset'):
            v.drop(columns='derived').sort_values('source').to_csv(dest/(ds+'.csv'),index=False)
        if len(selected)==4:g.to_csv(dest/'totals.csv')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('base',type=Path);a.add_argument('dest',type=Path)
    a.add_argument('--temporary',type=Path)
    a.add_argument('--workers',type=int,default=2)
    a.add_argument('--pilot',action='store_true')
    a.add_argument('--studies',nargs='+',default=['Stieger','Forenzo','Wang','Kim'])
    args=a.parse_args()
    run(args.base,args.dest,args.temporary or args.base,args.workers,args.studies,args.pilot)
