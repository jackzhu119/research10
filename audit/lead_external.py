"""S724. Recover true two-site inputs for a three-file test on BI2015a.
Korczowski et al., Zenodo 10.5281/zenodo.3266930, CC BY 4.0.
Gap groups are technical units and not assumed to be character identities.
"""
import io,json,hashlib,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
from first_order import ROOT,BASE,tab
from rotation_decomposition import save
from typing_packets import digest
from marker_views import SOURCE,schedule,names

PANEL='bi2015'
OUT=BASE/'s724epochs'
STUDY=list(range(2,44))
FS=512
META=BASE/'impact_search'


def inventory():
    meta=json.loads((META/'bi2015.json').read_text())
    assert meta['doi']=='10.5281/zenodo.3266930'and meta['metadata']['license']['id']=='cc-by-4.0'
    d={r['key']:r for r in meta['files']}
    assert sum(k.endswith('_mat.zip')for k in d)==43
    return d


def verifyfile(f,key):
    r=inventory()[key]
    assert r['size']==f.stat().st_size
    with f.open('rb')as b:
        assert 'md5:'+hashlib.file_digest(b,'md5').hexdigest()==r['checksum']


def sites():
    p=META/'bi2015_header.csv'
    verifyfile(p,'Header.csv')
    a=p.read_text().strip().upper().split(',')
    assert len(a)==35 and a[0]=='TIME'and a[-2:]==['TRIGGER','TARGET']
    assert len(set(a))==35 and a[14]=='CZ'
    return tuple(a[1:-2])


def path(i,j,base=OUT):
    return base/f'{i:02d}-{j}.npz'


def extract(z):
    if z.shape[0]<z.shape[1]:z=z.T
    assert z.shape[1]==35 and np.isfinite(z).all()
    tri=z[:,-2].astype(int)
    np.testing.assert_array_equal(tri,z[:,-2])
    assert set(tri)=={0,1}
    t,j,_,meta=schedule(PANEL,tri,FS)
    cutoff=np.r_[0,np.flatnonzero(np.diff(t)>=2*FS)+1,len(t)]
    # A second implementation drops only incomplete tails in each gap segment.
    use=np.vstack([np.arange(a,a+(b-a)//12*12).reshape(-1,12)for a,b in zip(cutoff,cutoff[1:])])
    np.testing.assert_array_equal(use,j)
    take=(t[j[:,0]]>=round(.6*FS))&(t[j[:,-1]]+round(.6*FS)<=len(z))
    assert take.all()
    s=t[j].ravel()
    block=np.searchsorted(cutoff[1:],j.ravel(),side='right')
    assert not ((np.diff(s)<308)&(np.diff(block)!=0)).any()
    assert (block.reshape(-1,12)==block[::12,None]).all()
    # Half-open [0,600 ms). Only electrode samples enter bin means.
    x=z[:,1:33]
    b=(np.arange(13)*FS+19)//20
    assert b[-1]==308 and s[-1]+b[-1]<=len(x)
    q=np.stack([x[s[:,None]+np.arange(l,r)].mean(1,dtype=float)for l,r in zip(b,b[1:])],2)
    # Independent sample-index grouping on the physical 1st and 32nd sites.
    u=(x[:,0].astype(float)-x[:,-1])[s[:,None]+np.arange(b[-1])]
    v=np.stack([u[:,np.arange(b[-1])*20//FS==i].mean(1)for i in range(12)],1)
    err=abs(q[:,0]-q[:,-1]-v).max()
    np.testing.assert_allclose(q[:,0]-q[:,-1],v,rtol=1.e-8,atol=1.e-8)
    assert set(z[:,-1])=={0,1}and z[:,-1].sum()==z[t,-1].sum()
    y=z[s,-1].astype(int)
    assert (y.reshape(-1,12).sum(1)==2).all()
    return dict(x=q,y=y,group=block,tick=s,native_samples=len(z),onsets=len(t),
                remainder=meta['remainder'],nsegments=meta['segments'],error=err)


def batch(number):
    d=SOURCE/PANEL/('%02d'%number)
    wanted=sorted(k for k in inventory()if k.endswith('_mat.zip'))[4*number-4:4*number]
    for file in wanted:
        i=int(file.split('_')[1])
        f=d/file
        verifyfile(f,file)
        with zipfile.ZipFile(f)as archive:
            parts=sorted(names(PANEL,archive))
            assert sorted(p for k,p in parts)==['session1','session2','session3']
            for k,p in parts:
                j=int(p[-1])
                a=loadmat(io.BytesIO(archive.read(k)))
                rows=[v for v in a.values()if isinstance(v,np.ndarray)and v.ndim==2 and max(v.shape)>5000]
                assert len(rows)==1
                data=extract(rows[0])
                save(path(i,j),**data,sites=sites(),md5=inventory()[file]['checksum'])
                del a,rows,data
    print('Reconstructed',len(wanted),'participants from original files, batch',number,flush=True)


def seals():
    return [dict(session=j,**digest([path(i,j)for i in range(1,44)]))for j in [1,2,3]]


def check():
    assert seals()==pd.read_csv(ROOT/'results/S724/input_seal.csv').to_dict('records')


def validate():
    old=pd.read_csv(ROOT/'results/S426/coverage.csv').set_index('phase')
    data=[]
    for j in (1,2,3):
        for i in range(1,44):
            with np.load(path(i,j))as z:
                assert tuple(z['sites'])==sites()
                g=z['group'];t=z['tick'];y=z['y']
                data.append(dict(session=j,pilot=int(i==1),people=1,events=len(y),targets=sum(y),
                       complete=len(y)//12,groups=len(np.unique(g)),fewest=len(np.unique(g)),
                       onsets=int(z['onsets']),segments=int(z['nsegments']),samples=int(z['native_samples']),
                       remainder=int(z['remainder']),direct_max=float(z['error'])))
    d=pd.DataFrame(data)
    for j,v in d.groupby('session'):
        u=old.loc['session'+str(j)]
        for k in ['people','onsets','segments','samples','complete','remainder']:assert v[k].sum()==u[k]
    used=d[(d.pilot==0)&(d.session<3)]
    ag={k:('min'if k=='fewest'else'max'if k=='direct_max'else'sum')for k in d if k not in ['session','pilot']}
    t=d.groupby(['session','pilot']).agg(ag).reset_index()
    tab(724,'input_seal',seals());tab(724,'coverage',t)
    assert used.fewest.min()>=5
    check()
    print(t.to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='check':validate()
    else:batch(int(sys.argv[1]))
