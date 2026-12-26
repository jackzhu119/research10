"""S379. Extract anonymous bags from one sensor. The hidden evaluation key is separate."""
from pathlib import Path
import os, io, zipfile, json, hashlib
from scipy.io import loadmat
import numpy as np
from appliance import streams, parse
from appliance_native import catalog, describe, digest

BASE = Path(os.environ.get('SHM', '/dev/shm/r10tmp'))
CACHE = BASE/'a376cache'
SENSORS = dict(DL=208,EL=223,TV=213,BS=204)

def cz(g):
    doc=(BASE/'s277meta'/('nm000%d'%SENSORS[g])/'README.md').read_text()
    ch=doc.split('Channel names**: ')[1].splitlines()[0].split(', ')
    assert len(ch)==31 and ch.count('Cz')==1
    return ch.index('Cz')

def bag(x,frames,g):
    rows=[]
    for f in frames:
        if not (f.eligible and f.phase=='Q'):continue
        key=f.stream+'-'+str(f.number)
        seed=int(hashlib.sha256(('bag-379-'+key).encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(seed)
        order=rng.permutation(len(f.ticks))
        t=np.array(f.ticks)[order]
        grid=t[:,None]+np.arange(-100,300)
        assert grid.min()>=0 and grid.max()<len(x)
        u=x[grid].astype('float64')
        u-=u[:,:100].mean(1,keepdims=True)
        assert np.isfinite(u).all()
        rows.append(dict(key=key,person=f.person,order=order,lag=t-t.min(),cue=f.cue,
                         digits=np.array(f.digits)[order],wave=u.astype('float32')))
    return rows

def extract(g,p,recs):
    if g not in SENSORS:return
    out=BASE/'s379features'/g
    out.mkdir(exist_ok=True,parents=True)
    dest=out/(p.stem[-4:]+'.npz')
    if dest.exists():return
    rows=[]
    idx=cz(g)
    bypath={v['source'][13]:v for k,v in recs.items() if k[4]=='Q'}
    with zipfile.ZipFile(p) as z:
        for row in json.loads(z.read('manifest.json'))['items']:
            if row['sha256'] not in bypath:continue
            v=bypath[row['sha256']]
            b=z.read(row['member'])
            assert digest(b)==row['sha256']
            a=loadmat(io.BytesIO(b),variable_names=['sig_vec'])
            x=np.ascontiguousarray(a['sig_vec'].T)
            assert digest(x)==v['hashes'][0]
            rows.extend(bag(x[:,idx],parse(v)[0],g))
    data={k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,**data)
    with np.load(tmp,allow_pickle=False) as a:
        assert all(np.array_equal(a[k],v) for k,v in data.items())
    tmp.replace(dest)

if __name__=='__main__':
    import sys
    g=sys.argv[1]
    recs={v['source'][0]:v for v in streams(json.loads((BASE/'s281'/(g+'.json')).read_bytes()))}
    for j in sys.argv[2:]:
        p=CACHE/('Appliance-%s-%04d.zip'%(g,int(j)))
        extract(g,p,recs)
        p.unlink()
    print('verified',g,len(sys.argv)-2)
