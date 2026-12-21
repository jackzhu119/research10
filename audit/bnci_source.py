"""Fetch the two original BNCI competition releases without redistributing the recordings."""
import csv,hashlib,json,requests,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT='https://bnci-horizon-2020.eu/database/data-sets/'
RELEASE={'A':'001-2014','B':'004-2014'}
def get(job):
    cache,g,k=job
    f=cache/k
    uri=ROOT+RELEASE[g]+'/'+('description.pdf' if k.endswith('.pdf') else k)
    if not f.exists():
        for i in range(3):
            try:
                a=requests.get(uri,timeout=(20,140));a.raise_for_status();v=a.content
                if not (v.startswith(b'%PDF-') or v.startswith(b'MATLAB 5.0 MAT-file')):raise ValueError('Unexpected format')
                if len(v)!=int(a.headers.get('Content-Length',len(v))):raise ValueError('Truncated response')
                f.write_bytes(v);break
            except (requests.RequestException,ValueError):
                if i>=2:raise
    with f.open('rb') as s:h=hashlib.file_digest(s,'sha256').hexdigest()
    return dict(study=RELEASE[g],file=k,url=uri,bytes=f.stat().st_size,sha256=h)
def run(cache,dest,workers):
    cache.mkdir(exist_ok=True,parents=True)
    jobs=[(cache,g,k) for g in RELEASE for k in [g+'.pdf']+[f'{g}{i:02}{z}.mat' for i in range(1,10) for z in 'TE']]
    with ThreadPoolExecutor(workers) as e:rows=list(e.map(get,jobs))
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        with dest.open() as f:prior=list(csv.DictReader(f))
        assert [(r['file'],r['sha256']) for r in prior]==[(r['file'],r['sha256']) for r in rows]
    else:
        with dest.open('w') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            wr.writeheader();wr.writerows(rows)
    print('verified local source table',len(rows),sum(r['bytes'] for r in rows))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
