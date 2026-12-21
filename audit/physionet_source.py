"""Download only the two unilateral EEGMMIDB tasks, checking the publisher index."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,sys,threading,time
import requests

ROOT='https://physionet.org/files/eegmmidb/1.0.0/'
MIRRORS=('https://physionet-open.s3.us-east-1.amazonaws.com/eegmmidb/1.0.0/',
         'https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/',ROOT)
SOURCE={'SHA256SUMS.txt':'7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208',
        'RECORDS':'02d1de9c00511d3b7548a6b59bdf209c819db025518ddcc52b21fd3b2b9de4a8'}
LOCAL=threading.local()
def digest(blob):return hashlib.sha256(blob).hexdigest()
def obtain(base,k,h):
    f=base/Path(k).name
    if f.is_file() and digest(f.read_bytes())==h:return f
    if not hasattr(LOCAL,'session'):LOCAL.session=requests.Session()
    for trial in range(6):
        try:
            r=LOCAL.session.get(MIRRORS[trial%len(MIRRORS)]+k,timeout=(15,90))
            r.raise_for_status()
            if digest(r.content)!=h:raise ValueError('Digest mismatch')
            g=f.with_suffix(f.suffix+'.part')
            g.write_bytes(r.content);g.replace(f)
            return f
        except (requests.RequestException,ValueError) as e:
            if trial>=5:raise
            time.sleep(min(4,2**trial))
def index(base):
    for k,h in SOURCE.items():obtain(base,k,h)
    allfiles={k:h for h,k in (r.split() for r in (base/'SHA256SUMS.txt').read_text().splitlines() if r.strip())}
    declared=set((base/'RECORDS').read_text().splitlines())
    source=[]
    for p in range(1,110):
        for run in (4,8,12,3,7,11):
            name=f'S{p:03}/S{p:03}R{run:02}.edf'
            assert name in declared
            for k in [name,name+'.event']:
                source.append((base,k,allfiles[k]))
    return source
def fetch(job):
    base,k,h=job
    try:
        f=obtain(base,k,h)
        return dict(source=k,sha256=h,bytes=f.stat().st_size),None
    except Exception as e:return None,(k,str(e))
def run(base,dest,workers):
    base.mkdir(exist_ok=True,parents=True)
    source=index(base)
    verified=[];failed=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,(r,e) in enumerate(pool.map(fetch,source),1):
            if e:failed.append(e)
            else:verified.append(r)
            if i%100==0:print(i,len(verified),len(failed),flush=True)
    if failed:raise ValueError((len(failed),failed[:8]))
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/'source.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=['source','sha256','bytes'],lineterminator='\n')
        wr.writeheader();wr.writerows(verified)
    print('verified',len(verified),sum(r['bytes'] for r in verified))
if __name__=='__main__':run(*map(Path,sys.argv[1:3]),int(sys.argv[3]))
