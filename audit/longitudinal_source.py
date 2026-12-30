"""S733-735 BCIAUT source readback. One verified Drive archive at a time."""
from itertools import combinations
from pathlib import Path
import sys,io,zipfile,hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from bciaut_parse import ZIP,manifest,check,name,KEYS,OUT as REGISTER,CHANNELS,FOLDER
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from bipolar_choice import means,centered
DATA=BASE/'s734inputs'
VISITS=tuple(range(1,8))
PEOPLE=tuple(range(2,16))
PHASES=('train','test')
SITES=tuple(s.upper()for s in CHANNELS)
EDGES=np.array(list(combinations(range(len(SITES)),2)))
JOBS=[(i,j)for i in PEOPLE for j in VISITS]


def path(p,v,phase='train'):
    return DATA/phase/name(p,v)


def raw_sha(f,key):
    with f.open('rb')as stream:return hashlib.file_digest(stream,key).hexdigest()


def preflight():
    check('keys')
    r=pd.read_csv(ROOT/'results/S550/source.csv').iloc[0]
    assert raw_sha(FOLDER/'release.json','sha256')==r.metadata_sha256_data
    assert raw_sha(FOLDER/'methods.xml','sha256')==r.article_sha256
    assert r.release=='10.5281/zenodo.19005186'
    assert len(manifest())==15


def binned(x):
    n=len(x)
    # Only epoch-local operations. Compare site-bin differencing with
    # raw pair differencing before binning in *all* 28 combinations.
    a=means(x[:,:,50:200],250)
    b=centered(a)
    idx=[50+(j*250+19)//20 for j in range(13)]
    err=0.
    scale=max(1.,abs(a).max())
    for k,l in EDGES:
        d=x[:,k,50:200].astype(float)-x[:,l,50:200]
        w=np.stack([d[:,i-50:j-50].sum(1)/(j-i)for i,j in zip(idx,idx[1:])],1)
        delta=w-w.mean(1,keepdims=True)-(b[:,k]-b[:,l])
        err=max(err,np.max(np.abs(delta)))
    assert err/scale<2.e-12
    return a,err/scale


def read(archive,p,v,phase):
    root=f'SBJ{p:02d}/S{v:02d}/{phase.capitalize()}/'
    def text(k):return np.loadtxt(io.BytesIO(archive.read(root+k+'.txt')),dtype=int,ndmin=1)
    total=20 if phase=='train'else 50
    m=10 if phase=='train'else int(text('runs_per_block')[0])
    assert 3<=m<=10
    site=text(phase+'Events')-1;y=text(phase+'Targets');target=text(phase+'Labels')-1
    assert site.shape==y.shape==(total*8*m,)and target.shape==(total,)
    assert np.isin(target,np.arange(8)).all()and np.isin(site,np.arange(8)).all()
    cmd=np.repeat(np.arange(total),m*8)
    assert np.array_equal(site==target[cmd],y)
    assert np.all(y.reshape(-1,8).sum(1)==1)
    assert np.all(np.eye(8,dtype=int)[site].reshape(total,m*8,8).sum(1)==m)
    bad=np.any(np.sort(site.reshape(-1,8),axis=1)!=np.arange(8),axis=1)
    with np.load(KEYS/name(p,v))as f:
        for key,value in dict(y=y,block=cmd,object=target,flash=site).items():
            np.testing.assert_array_equal(f[phase+'_'+key],value)
    k=phase+'Data'
    x=loadmat(io.BytesIO(archive.read(root+k+'.mat')),variable_names=[k])[k]
    assert x.shape==(8,350,len(y))and np.isfinite(x).all()
    x=x.transpose(2,0,1)
    a,err=binned(x)
    if p in PEOPLE:
        if phase=='train':
            save(path(p,v,phase),x=a,y=y,command=cmd,sites=SITES)
        else:
            # The dense and bipolar calibration code uses neither the test
            # signal nor its outcomes. Keep the known display stream separate.
            save(path(p,v,phase),x=a,flash=site,sites=SITES)
    return dict(part='held'if p in PEOPLE else'pilot',phase=phase,recordings=1,
           units=total,entries=len(y),roles=int(y.sum()),cycles=len(bad),irregular=int(bad.sum()),
           signal_values=x.size,differences=len(y)*len(EDGES)*12,relative_to_peak=err)


def parse(p):
    row=manifest()[p-1];source=ZIP/row['file']
    reg=pd.read_csv(REGISTER/f'zip-{p:02d}.csv').iloc[0]
    assert reg.person==p and reg.bytes==source.stat().st_size==row['bytes']
    assert raw_sha(source,'sha256')==reg.sha256
    assert raw_sha(source,'md5')==row['identity'].split(':')[1]
    with zipfile.ZipFile(source)as z:
        assert len([r for r in z.infolist()if not r.is_dir()])==reg.files
        rows=[read(z,p,v,q)for v in VISITS for q in PHASES]
    f=DATA/'checks'/f'{p:02d}.csv';f.parent.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(f,index=False)
    print('Revalidated one archive',sum(r['entries']for r in rows),'epochs',flush=True)


def seal():
    return [dict(phase=t,**digest([path(i,j,t)for i,j in JOBS]))for t in PHASES]


def verify():
    assert seal()==pd.read_csv(ROOT/'results/S734/input_seal.csv').to_dict('records')


def summarize():
    d=pd.concat([pd.read_csv(DATA/'checks'/f'{p:02d}.csv')for p in range(1,16)])
    assert len(d)==210
    assert d.entries.sum()==466000 and d.irregular.sum()==5
    r=d.groupby(['part','phase']).agg({k:('sum'if k!='relative_to_peak'else'max')for k in d.columns[2:]}).reset_index()
    old=pd.read_csv(ROOT/'results/S550/fidelity.csv')
    assert (r.entries==old.events).all()and (r.signal_values==old['values']).all()
    tab(734,'coverage',r)
    tab(734,'input_seal',seal())
    verify()
    print(r.to_string(index=False))


if __name__=='__main__':
    preflight()
    if sys.argv[1:]:
        for p in map(int,sys.argv[1:]):parse(p)
    else:summarize()
