"""S282+ version-pinned acquisition into a volatile buffer.

The archive includes complete publisher-verified inputs and private file receipts.
Filenames used below come only from previously pinned release manifests. Do not
run any scripts bundled with external data.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from collections import Counter
import sys,io,os,threading,time,json,hashlib,re
import requests
import pandas as pd
from replay_source import plan,manifest,pin,gitid,HOST,ROOT

SPEAK=['nm000199','nm000195']
METASET=SPEAK+['nm000127','nm000217','nm000202','nm000244','nm000215','nm000136',
                 'on004816','on004817','on004018','on005429','on007056','on007069','nm000132']
def metadata(k,p):
    if p in ('sourcedata/README.md','sourcedata/sourcedata_provenance.json'):return True
    if p.startswith('code/')and p.endswith('.metadata.yaml'):return True
    if k in SPEAK and p.startswith('sourcedata/') and p.endswith(('.vhdr','.vmrk')):return True
    if k=='on005429'and p.startswith('sourcedata/')and p.endswith('.mat'):return True
    if p.startswith('sub-')and p.endswith(('.vhdr','.vmrk')):return True
    return False

def inventory(base,k):
    r=next(a for a in plan(base)if a['dataset']==k)
    allrows=manifest(base,r)
    assert len({u['path']for u in allrows})==len(allrows)
    return allrows

def members(base,k,selector):
    r=next(a for a in plan(base)if a['dataset']==k)
    out=[]
    for u in inventory(base,k):
        p=u['path']
        if not selector(k,p):continue
        assert not Path(p).is_absolute()and '..'not in Path(p).parts
        assert u['bytes_url']==HOST+k+'/'+r['version']+'/'+p
        assert u['checksum_algorithm']in ('git','sha256','md5')
        out.append(dict(dataset=k,file=p,url=u['bytes_url'],size=u['size'],
                        method=u['checksum_algorithm'],checksum=u['checksum']))
    return sorted(out,key=lambda v:v['file'])

def verify(path,r):
    if path.stat().st_size!=r['size']:raise IOError('size mismatch')
    with path.open('rb')as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    actual=gitid(path.read_bytes())if r['method']=='git'else sha
    if r['method']=='md5':
        with path.open('rb') as f:actual=hashlib.file_digest(f,'md5').hexdigest()
    if actual!=r['checksum']:raise IOError('file checksum mismatch')
    return sha

LOCAL=threading.local()
def grab(job):
    base,r,stop=job
    if stop.is_set():return None
    if not hasattr(LOCAL,'session'):LOCAL.session=requests.Session()
    path=base/r['dataset']/r['file']
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_name(path.name+'.part')
        n=tmp.stat().st_size if tmp.exists()else 0
        size=r['size']
        if n>size:raise ValueError('invalid partial length')
        if not size:tmp.touch()
        while n<size:
            j=min(n+16*2**20,size)-1
            for attempt in range(7):
                if stop.is_set():return None
                try:
                    with LOCAL.session.get(r['url'],headers={'Accept-Encoding':'identity','Range':f'bytes={n}-{j}'},
                            timeout=(20,120),stream=True)as resp:
                        if resp.status_code==429:
                            time.sleep(min(240,max(15,int(resp.headers.get('Retry-After','45')))))
                        resp.raise_for_status()
                        if resp.status_code==206:
                            if resp.headers.get('Content-Range')!=f'bytes {n}-{j}/{size}':raise ValueError('range mismatch')
                        elif n or j!=size-1 or resp.status_code!=200:raise ValueError('range unsupported')
                        a=resp.content
                        if len(a)!=j+1-n:raise ValueError('truncated')
                        break
                except (requests.RequestException,ValueError)as exc:
                    if attempt==6 or (attempt>=2 and getattr(getattr(exc,'response',None),'status_code',0)==503):
                        stop.set()
                        raise IOError('retrieval interrupted '+type(exc).__name__)from None
                    time.sleep(min(2**attempt,30))
            with tmp.open('ab')as f:f.write(a)
            n=j+1
        try:verify(tmp,r)
        except IOError:
            tmp.unlink()
            raise
        tmp.rename(path)
    return {**r,'sha256':verify(path,r)}

def download(folder,rows,workers=6):
    assert len(rows)==len(set((x['dataset'],x['file'])for x in rows))and len(rows)
    folder.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(workers)as pool:
        stop=threading.Event()
        jobs=[pool.submit(grab,(folder,r,stop))for r in rows]
        values=[f.result()for f in as_completed(jobs)]
    if any(v is None for v in values):raise IOError('retrieval interrupted by network')
    d=pd.DataFrame(values).sort_values(['dataset','file'])
    d.to_csv(folder/'pins.csv',index=False)
    print('verified',len(d),d['size'].sum(),d.dataset.nunique(),flush=True)
    return d

def meta(base):
    rows=[x for k in METASET for x in members(base,k,metadata)]
    d=download(base/'s282aux',rows)
    out=[]
    for k,w in d.groupby('dataset'):
        out.append(dict(dataset=k,n=len(w),bytes=w['size'].sum(),sha256=pin(w.sha256.str.cat().encode()),
                        **{s:int(w.file.str.endswith('.'+s).sum())for s in ['vhdr','vmrk','mat','json','yaml','md']}))
    pd.DataFrame(out).to_csv(ROOT/'catalog/replay_auxiliary.csv',index=False)

if __name__=='__main__':meta(Path(sys.argv[1]))
