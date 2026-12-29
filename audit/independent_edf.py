"""S594. Replay equal-size physical-scale choices against locked native scores.

Only original signal channels are recoded, never event annotations. The
temporary conversion is checked by a separate EDF reader. These files
are not distributed and never overwrite originals.
"""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from hashlib import sha256
import json,sys,re
import numpy as np
import pandas as pd
from format_source import DEST,load
from format_precision import edf,raw32
from dreyer_rest import RAW,CHANNELS,LOG
from rest_sources import BASE,ROOT,legacy,digest,tab,Q,signals,covs
from rest_blind import OUT,heads
from rest_mdm import measured,subset,score,FULL,MOTOR
from edf_guard import encode,decode
from rotation_decomposition import save

AUD=BASE/'s594audit'
RESULT=BASE/'s594views'
ARMS=['native','public','shared_nearest','separate_trunc','separate_nearest']


def entries():
    f=DEST/'manifest.json'
    assert digest(f)=='311c9b13f007d615d26f172303fd0133343eb31d4530b28d823e56b47f502e7d'
    out={}
    for z in json.loads(f.read_bytes()):
        path=z['path']
        if not path.startswith('sourcedata/')or not path.endswith('.edf'):continue
        m=re.fullmatch(r'sourcedata/sub-([0-9]{2})/eeg/sub-\1_task-R([1-6])(acquisition|online)_eeg.edf',path)
        assert m and z['checksum_algorithm']=='sha256' and z['size']<20_000_000
        assert z['bytes_url']=='https://data.nemar.org/nm000250/v1.0.6/'+path
        key=(int(m[1]),int(m[2]))
        assert (key[1]<3)==(m[3]=='acquisition')and key not in out
        out[key]=z
    assert len(out)==519 and sum(z['size']for z in out.values())==7502435426
    return out


def native(f):
    names,z=raw32(f)
    raw=f.read_bytes()
    fields=lambda off,dt:np.frombuffer(raw,offset=256+off*32,dtype=dt,count=32)
    assert len(set(names))==len(names)==32
    assert all(k.strip(b'\0 ').lower()in (b'uv',b'\xb5v')for k in fields(96,'S8'))
    u0=fields(120,'<i8').astype(float);u1=fields(128,'<i8').astype(float)
    v0=fields(104,'<f8');v1=fields(112,'<f8')
    gain=(v1-v0)/(u1-u0)
    assert np.isfinite(gain).all()and (gain>0).all()
    x=z*gain[:,None]+(v0-gain*u0)[:,None]
    assert np.isfinite(x).all()
    n=z.shape[1]
    j=256*33+n*32*8
    count=int.from_bytes(raw[j+4:j+8],'little')
    t=np.frombuffer(raw,'<u4',count=count,offset=j+8).astype(int)-1
    label=np.frombuffer(raw,'<u2',count=count,offset=j+8+4*count)
    # Take cue support only. Outcomes live in the separate label archive.
    return names,x,t[np.isin(label,[769,770])],gain.min()


def check_writer(f,counts,low,high):
    import pyedflib
    b=bytearray(f.read_bytes())
    d=int(b[252:256]);h=int(b[184:192]);r=int(b[236:244])
    assert d==33 and h==256*34 and counts.shape[0]==32
    for offset,values in [(104,low),(112,high)]:
        field=''.join(v.ljust(8)for v in values).encode('ascii')
        assert len(field)==256
        j=256+offset*d
        b[j:j+256]=field
    n=counts.shape[1]
    assert 0<=r*512-n<512
    # Samples after the native recording are file padding, never analysed.
    padding=np.pad(counts,((0,0),(0,r*512-n)),mode='edge')
    y=np.frombuffer(b,dtype='<i2',offset=h).reshape(r,-1)
    y[:,:32*512]=padding.reshape(32,r,512).transpose(1,0,2).reshape(r,-1)
    assert len(b)==f.stat().st_size
    with TemporaryDirectory(dir=BASE)as td:
        dest=Path(td)/'sixteen.edf'
        dest.write_bytes(b)
        with pyedflib.EdfReader(str(dest))as reader:
            assert reader.signals_in_file==32 and np.all(reader.getSampleFrequencies()==512)
            assert np.array_equal(reader.getPhysicalMinimum(),np.array(low,float))
            assert np.array_equal(reader.getPhysicalMaximum(),np.array(high,float))
            for i in range(32):
                assert np.array_equal(reader.readSignal(i,digital=True)[:n],counts[i])
    return n*32


def reference(c):
    return covs(signals(c,512)[0][:,:,-512:])


def run_one(p,r,row,prior,old,stored,h):
    f=DEST/row['path']
    assert digest(f)==row['checksum']
    g,=(RAW/f'D{p:02}').glob(f'*R{r}*.gdf')
    assert digest(g)==prior.sha
    names,x,t,gain=native(g)
    channels,digit,lo,hi=edf(f,x.shape[1])
    assert names==channels and len(t)==int(prior.events)
    a=x.min();b=x.max()
    predicted=np.trunc((x-a)*(65534/(b-a))-32767)
    delta=abs(predicted-digit)
    mismatch=int((delta!=0).sum());worst=int(delta.max())
    left=names[x.min(1).argmin()];right=names[x.max(1).argmax()]
    pick=[names.index(u)for u in FULL]
    seven=[names.index(u)for u in MOTOR]
    e=decode(digit,[lo]*32,[hi]*32)
    # Match legacy archive independently of the continuous causal replay.
    prev=old['run']==r
    np.testing.assert_array_equal(t,old['source_sample'][prev])
    q=t[:,None]+np.arange(-1536,512)
    edfc=reference(e[pick][:,q].transpose(1,0,2))
    legacy_c=Q@old['cov'][prev]@Q.T
    norm=lambda u:np.linalg.norm(u,axis=(1,2))
    residual=float((norm(edfc-legacy_c)/norm(legacy_c)).max())
    def epochs(raw):
        v=signals(raw[pick],512)[0]
        return covs(v[:,t[:,None]+np.arange(512)].transpose(1,0,2))
    matrices=[epochs(x),epochs(e)]
    del predicted,e,delta
    for shared,rounding in [(True,True),(False,False),(False,True)]:
        code,low,high=encode(x,shared,rounding)
        wave=decode(code,low,high)
        if not shared and rounding:
            span=(np.array(high,float)-np.array(low,float))/65534
            # No operation on the removed leads can change a kept code.
            small,l0,h0=encode(x[seven])
            assert np.array_equal(small,code[seven])
            assert l0==[low[i]for i in seven] and h0==[high[i]for i in seven]
            residual_fraction=float((np.max(abs(wave-x),axis=1)/span).max())
            assert residual_fraction<=.500001
            readback=check_writer(f,code,low,high)
        if shared:shared_step=(float(high[0])-float(low[0]))/65534
        matrices.append(epochs(wave))
        del wave,code
    cube=np.stack(matrices)
    v=dict(person=p,run=r,n=len(t),values=digit.size,readback=readback,
        first=left,last=right,extreme_out=int(left not in MOTOR or right not in MOTOR),
        native_gain=gain,step=(hi-lo)/65534,step_shared=shared_step,
        step_independent=float(np.mean(span[seven])),max_half_step=residual_fraction,
        mismatch=mismatch,worst=worst,legacy_error=residual)
    scores={}
    for field in ('full','intact'):
        if field=='intact':cube=measured(cube,subset(FULL,MOTOR))
        m=np.stack([score(w,h[field+'_inverse'],h[field+'_scale'])-
                  stored[field+'_rest'][:,None]for w in cube])
        scores[field]=m.mean(1)
    return v,scores


def person(args):
    p,files=args
    key=f'dreyer-{p:02}'
    f=RESULT/(key+'.npz');ledger=AUD/(key+'.csv')
    if ledger.exists()and f.exists():
        s=pd.read_csv(ledger)
        assert set(s.seal)=={digest(f)}and set(s.run)==set(files)
        return len(s)
    s=pd.read_csv(LOG/f'D{p:02d}.csv')
    s=s[(s.run>0)&(s.omit==0)].sort_values('run')
    assert set(s.run)==set(files)
    with ZipFile(legacy(1709+(p-1)//10))as z:
        with np.load(BytesIO(z.read(f'cache/Dreyer/D{p:02}.npz')))as a:
            old=dict(source_sample=a['source_sample'],run=a['run'],cov=a['cov'][:,0].astype(float))
    with np.load(OUT/(key+'.npz'))as z:
        anchor={k:z[k]for k in ['intact','full','intact_rest','full_rest']}
    values=[];margins=[]
    for row in s.itertuples():
        v,b=run_one(p,int(row.run),files[int(row.run)],row,old,anchor,heads())
        values.append(v);margins.append(b)
    a={k:np.concatenate([g[k]for g in margins],axis=1)for k in ('full','intact')}
    for k in a:
        np.testing.assert_allclose(a[k][0],(anchor[k]-anchor[k+'_rest'][:,None]).mean(0),atol=5.e-9)
    save(f,**a)
    r=pd.DataFrame(values)
    r['seal']=digest(f)
    AUD.mkdir(exist_ok=True)
    r.to_csv(ledger,index=False)
    return len(values)


def batch(lo,hi):
    todo=entries()
    files={p:{r:z for (j,r),z in todo.items()if j==p}for p in range(lo,hi+1)}
    with ThreadPoolExecutor(4)as e:
        a=list(e.map(load,[row for rows in files.values()for row in rows.values()]))
    print('verified',len(a),'native public EDFs',sum(a),flush=True)
    with ProcessPoolExecutor(2)as e:
        rows=list(e.map(person,files.items()))
    assert sum(rows)==len(a)
    print('validated',lo,hi,sum(rows),flush=True)


def seal():
    ds=[pd.read_csv(AUD/f'dreyer-{i:02}.csv')for i in range(1,88)]
    d=pd.concat(ds)
    assert len(d)==519 and d.n.sum()==20752 and d.readback.sum()==d['values'].sum()
    h=[]
    for i,u in enumerate(ds,1):
        r=digest(RESULT/f'dreyer-{i:02}.npz')
        assert set(u.seal)=={r}
        h.append(r)
    result=dict(people=len(h),runs=len(d),events=d.n.sum(),readback=d.readback.sum(),
        max_legacy_error=d.legacy_error.max(),max_half_step=d.max_half_step.max(),
        export_trunc_wrong=d.mismatch.sum(),max_count_diff=d.worst.max(),
        outside=d.extreme_out.sum(),max_step=d.step.max(),median_step=d.step.median(),
        median_independent=d.step_independent.median(),
        assessment=sha256(''.join(h).encode()).hexdigest())
    tab(594,'proof',[result]);print(result)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:batch(*map(int,sys.argv[1:]))
