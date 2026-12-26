"""S380–382. Public pinned native controls. Training/data files never go to git."""
from pathlib import Path
import os,sys,hashlib,json,re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time
import requests
import pandas as pd
from measure_source import BASE,ROOT

DOC=BASE/'s376lit'
SOURCE=BASE/'s380raw'
BIG='https://physionet.org/files/bigp3bci/1.0.0/'
ORIGINS={
    'epmanifest':'https://data.nemar.org/nm000231/v1.0.3/manifest.json',
    'ep_prov':'https://raw.githubusercontent.com/nemarDatasets/nm000231/v1.0.3/sourcedata/sourcedata_provenance.json',
    'spmanifest':'https://data.nemar.org/nm000259/v1.1.0/manifest.json',
    'bigp3sha':BIG+'SHA256SUMS.txt',
    'bigp3r':BIG+'README.md',
    'bigmanual':BIG+'bigP3BCI_v1_0_0.pdf',
    'biglic':BIG+'LICENSE.txt'
}
def sha(b):return hashlib.sha256(b).hexdigest()


def source_book():
    DOC.mkdir(exist_ok=True,parents=True)
    meta=ROOT/'catalog/registered_controls.csv'
    records=[]
    for key,url in ORIGINS.items():
        p=DOC/key
        if not p.exists():
            r=requests.get(url,timeout=90);r.raise_for_status()
            p.write_bytes(r.content)
        records.append(dict(key=key,url=url,sha256=sha(p.read_bytes()),bytes=p.stat().st_size))
    if meta.exists():
        assert all(a['sha256']==b['sha256'] and a['key']==b['key']
            for a,b in zip(records,pd.read_csv(meta).to_dict('records'),strict=True))
    else:pd.DataFrame(records).to_csv(meta,index=False)
    return records


def catalog():
    source_book()
    records=defaultdict(list)
    ep={a['file']:a for a in json.loads((DOC/'ep_prov').read_bytes())['files']}
    for g,src,ext in [('EP','epmanifest','_epochs.mat'),('SP','spmanifest','.dat')]:
        files=json.loads((DOC/src).read_bytes())
        for r in files:
            if not r['path'].startswith('sourcedata/') or not r['path'].endswith(ext):continue
            path=r['path'].removeprefix('sourcedata/')
            assert '..' not in path and not path.startswith('/')
            assert r['checksum_algorithm']=='sha256'
            if g=='EP':assert (r['checksum'],r['size'])==(ep[path]['sha256'],ep[path]['bytes'])
            assert r['bytes_url']==ORIGINS[src].rsplit('/',1)[0]+'/'+r['path']
            records[g].append(dict(path=path,url=r['bytes_url'],sha256=r['checksum'],size=r['size']))
    assert len(records['EP'])==len(ep)==192
    assert len(records['SP'])==60
    big={}
    for row in (DOC/'bigp3sha').read_text().strip().splitlines():
        h,p=row.split(None,1)
        assert p not in big and '..' not in p and not p.startswith('/')
        big[p]=h
        if not p.endswith('.edf'):continue
        _,study,person,session,phase,*other=p.split('/')
        g=study[5:]
        if g in ('K','M','O','L','A'):
            records[g].append(dict(path=p,url=BIG+p,sha256=h,size=None))
    for name in ['bigp3r','bigmanual','biglic']:
        assert sha((DOC/name).read_bytes())==big[ORIGINS[name].split('/')[-1]]
    for g,items in records.items():
        items.sort(key=lambda d:d['path'])
        assert len(set(r['path']for r in items))==len(items)
    return records


def chunks(g,n):
    r=catalog()[g]
    if g=='EP':
        by=sorted({e['path'].split('/')[0] for e in r})
        return [a for a in r if a['path'].startswith(by[n-1]+'/')]
    size=dict(SP=40,K=32,M=42,O=35,A=39,L=33)[g]
    return r[(n-1)*size:n*size]


def pilot(g):
    r=catalog()[g]
    if g in ('EP','SP'):return [r[0]]
    d={}
    for item in r:
        key=tuple(item['path'].split('/')[4:6])
        d.setdefault(key,item)
    return list(d.values())


def fetch(p,rec):
    def good(b):
        return (rec['size'] is None or len(b)==rec['size']) and sha(b)==rec['sha256']
    if p.exists():
        assert good(p.read_bytes())
        return p.stat().st_size
    assert rec['url'].startswith((BIG,'https://data.nemar.org/'))
    # Reuse verified format pilot bytes. Never look up a missing input by basename alone.
    pilot_base=SOURCE/(p.relative_to(SOURCE).parts[0].split('-')[0]+'-00')
    ref=pilot_base/rec['path']
    urls=[rec['url']]
    if rec['url'].startswith(BIG):
        urls.append('https://physionet-open.s3.amazonaws.com/bigp3bci/1.0.0/'+rec['path'])
    status=''
    for j in range(3):
        try:
            if ref.exists():data=ref.read_bytes()
            else:
                a=requests.get(urls[j%len(urls)],timeout=(12,80))
                if not a.ok:
                    status=str(a.status_code)
                    continue
                data=a.content
            if not good(data):
                raise ValueError('unexpected public source digest for '+str(rec['sha256'])[:12])
            p.parent.mkdir(parents=True,exist_ok=True)
            tmp=p.with_suffix(p.suffix+'.part')
            tmp.write_bytes(data)
            assert good(tmp.read_bytes())
            tmp.replace(p)
            return len(data)
        except requests.RequestException as e:status=type(e).__name__
    return status or 'unavailable'


def batch(g,j=0,workers=3):
    records=pilot(g) if not j else chunks(g,j)
    assert records and j>=0
    path=SOURCE/('%s-%02d'%(g,j))
    remaining=records[:]
    for attempt in range(12):
        # Pause the entire batch on service-wide problems, rather than advancing
        # every item into a failing endpoint.
        if attempt:
            time.sleep(min(180,8*2**(attempt-1)))
        todo=[]
        with ThreadPoolExecutor(workers) as pool:
            for i in range(0,len(remaining),workers):
                group=remaining[i:i+workers]
                sizes=list(pool.map(lambda r:fetch(path/r['path'],r),group))
                failures=[r for r,q in zip(group,sizes) if not isinstance(q,int)]
                todo.extend(failures)
                if len(failures)==workers:
                    todo.extend(remaining[i+workers:])
                    break
        if not todo:break
        if len(todo)!=len(remaining) or attempt==0:print('Retrying incomplete group',g,j,len(todo),flush=True)
        remaining=todo
    else:raise ConnectionError('service unavailable for %d members of %s-%d'%(len(remaining),g,j))
    for item in records:assert sha((path/item['path']).read_bytes())==item['sha256']
    print(g,j,len(records),sum((path/r['path']).stat().st_size for r in records),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='catalog':
        print({k:len(v) for k,v in catalog().items()})
    else:
        for code in sys.argv[1:]:
            g,j=code.split('-')
            batch(g,int(j))
