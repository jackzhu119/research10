"""S353. Public OSF release downloads into volatile staging with hash checks."""
from replication_tree import D,ROOT,BASE
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from pathlib import Path
import requests,pandas as pd,re,hashlib
DIRECTORY={'9knds':'Weissman','c9vmx':'KanRaw','dnh7u':'KanProcessed'}
def choose(tag):
    a=pd.read_csv(D/'files.csv',dtype={'node':str,'uid':str})
    assert set(a.node)==set(DIRECTORY)
    a['source']=a.node.map(DIRECTORY)
    z=a[a.source==tag].copy()
    assert z.name.is_unique
    return z
def folder(tag):return BASE/('s353'+tag)
def digest(f):
    with f.open('rb')as p:return hashlib.file_digest(p,'sha256').hexdigest()
def fetch(r):
    assert re.fullmatch('[a-zA-Z0-9_-]+.tsv',r.name)
    f=folder(r.source)/r.name
    if f.exists()and digest(f)==r.sha256:return True
    assert re.fullmatch(r'https://osf.io/download/[a-z0-9]+/',r.public_url)
    alternatives=[r.public_url,f'https://files.osf.io/v1/resources/{r.node}/providers/osfstorage/{r.uid}',
       r.public_url.replace('io/download/','io/').rstrip('/')+'/download/']
    err=[]
    for url in alternatives:
        try:
            p=f.with_suffix('.part')
            with requests.get(url,stream=True,timeout=(30,120))as resp:
                if not resp.ok:err.append(resp.status_code);continue
                n=0
                with p.open('wb')as o:
                    for h in resp.iter_content(2**20):
                        n+=len(h)
                        if n>r.size:break
                        o.write(h)
                if n==r.size and digest(p)==r.sha256:p.replace(f);return True
                err.append(('size',n));p.unlink(missing_ok=True)
        except requests.RequestException as e:err.append(type(e).__name__);p.unlink(missing_ok=True)
    print('unavailable',r.name,err,flush=True)
    return False
def run(tag):
    a=choose(tag).copy();out=folder(tag);out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as pool:a['verified']=list(pool.map(fetch,a.itertuples(index=False)))
    good=a[a.verified]
    print(tag,len(good),'of',len(a),'bytes',good['size'].sum(),flush=True)
    if not good.empty:
        print('fields',[(g.name,(out/g.name).open('rb').readline()[:490])for g in good.itertuples()if g.folder.startswith('/Raw/')or tag!='Weissman'][:4])
        a[['source','node','name','size','sha256','date','public_url','verified']].to_csv(
            ROOT/f'catalog/replication_{tag}.csv',index=False)
    if len(a)!=len(good):raise SystemExit(1)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
