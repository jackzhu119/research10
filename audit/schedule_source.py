"""S423. Retrieve published Zenodo source files; no registration or account."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,sys,io,zipfile
import requests
import numpy as np
from scipy.io import whosmat,loadmat
from first_order import BASE,tab

IDS={'bi2012':2649069,'bi2014':3266223,'bi2015':3266930}
HOME=BASE/'s423source'


def items(g):
    data=json.loads((BASE/'s376lit'/g).read_text())
    assert data['metadata']['license']['id']=='cc-by-4.0'
    return {v['key']:v for v in data['files']}


def get(g,filename,folder):
    row=items(g)[filename]
    path=HOME/g/folder/filename
    path.parent.mkdir(exist_ok=True,parents=True)
    url=row['links']['self']
    assert url.startswith('https://zenodo.org/api/records/')
    err=[]
    for link in [url,'https://zenodo.org/records/%d/files/%s?download=1'%(IDS[g],filename),
                  'https://zenodo.org/records/%d/files/%s'%(IDS[g],filename)]:
        try:
            if path.is_file():b=path.read_bytes()
            else:
                r=requests.get(link,timeout=(25,95))
                r.raise_for_status()
                b=r.content
            assert len(b)==row['size']and 'md5:'+hashlib.md5(b).hexdigest()==row['checksum']
            if filename.endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(b))as z:assert z.testzip()is None
            if not path.exists():
                tmp=path.with_suffix(path.suffix+'.part')
                tmp.write_bytes(b)
                tmp.replace(path)
            return path
        except (requests.RequestException,AssertionError,zipfile.BadZipFile)as exc:err.append(str(exc)[:96])
    raise RuntimeError((g,filename,err))


def obtain(g,j):
    keys=sorted(items(g))
    if j==0:
        return [get(g,n,'metadata')for n in keys if n.lower()=='header.csv']
    pool=[f for f in keys if f.endswith('.zip')and not f.endswith('_csv.zip')]
    batch=pool[4*(j-1):4*j]
    assert batch
    with ThreadPoolExecutor(2)as t:
        return list(t.map(lambda s:get(g,s,'%02d'%j),batch))


def inspect(g):
    head=obtain(g,0)
    for h in head:print(g,h.read_text(errors='ignore')[:500],flush=True)
    name=sorted(s for s in items(g)if s.endswith('.zip')and not s.endswith('_csv.zip'))[0]
    q=get(g,name,'01')
    with zipfile.ZipFile(q)as pack:
        print(g,name,pack.namelist()[:13],flush=True)
        for n in [v for v in pack.namelist()if v.endswith('.mat')and not v.startswith('__MAC')][:3]:
            b=pack.read(n)
            keys=whosmat(io.BytesIO(b))
            print(n,keys[:6],flush=True)
            for key,shape,dt in keys:
                if len(shape)!=2 or max(shape)<5000:continue
                x=loadmat(io.BytesIO(b),variable_names=[key])[key]
                if x.shape[0]<x.shape[1]:x=x.T
                for c in (0,*range(16,x.shape[1])):
                    u,cnt=np.unique(x[:,c],return_counts=True)
                    if len(u)<100:print(c,len(u),list(zip(u.tolist(),cnt.tolist()))[:8],flush=True)
                    elif c==0:print('time',x[0,0],x[-1,0],len(x),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='inspect':
        for name in sys.argv[2:]:
            try:inspect(name)
            except (RuntimeError,ValueError) as exc:print(str(exc),flush=True)
    else:print('verified',len(obtain(sys.argv[1],int(sys.argv[2]))))
