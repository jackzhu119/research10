"""S781 reconcile the new release against official test EDFs, in memory."""
import sys
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
import requests
from physionet_panels import BASE,META,manual,BIG,sha
from prior_source import obtain

RAW=BASE/'s781edf'


def manifest():
    manual()
    rr=[]
    for line in (META/'bigp3sha').read_text().splitlines():
        h,p=line.strip().split(None,1)
        if '/Test/'in p and p.endswith('.edf')and any(f'/Study{g}/'in p for g in 'BFN'):
            assert p.startswith('bigP3BCI-data/') and '..'not in p
            rr.append((p,h))
    assert len(rr)==502 and len(dict(rr))==502
    return sorted(rr)


def read(pair):
    p,h=pair
    path=RAW/p
    b=path.read_bytes()
    assert sha(b)==h and b[:8].strip()==b'0'
    return b


def acquire(pair):
    p,h=pair
    path=RAW/p
    if path.is_file():return len(read(pair))
    if not RAW.resolve().is_relative_to(Path('/dev/shm')):raise ValueError("Use volatile memory")
    for j in range(5):
        try:
            r=requests.get(BIG+p,timeout=(10,70));r.raise_for_status();b=r.content
            assert sha(b)==h and b[:8].strip()==b'0'
            path.parent.mkdir(parents=True,exist_ok=True)
            path.with_suffix('.part').write_bytes(b)
            path.with_suffix('.part').replace(path)
            return len(read(pair))
        except (requests.RequestException,AssertionError):
            if j==4:raise
            time.sleep(3*(j+1))


def inspect(pair):
    acquire(pair);b=read(pair)
    n=int(b[252:256])
    names=[b[k:k+16].decode().strip()for k in range(256,256+16*n,16)]
    print(pair[0].split('/')[1],len(b),n, [q for q in names if q.startswith(('Selected','Stimulus','Target','A_', 'G_', '9_'))])


def main():
    rr=manifest()
    if sys.argv[1]=='test':
        with ThreadPoolExecutor(3)as pool:list(pool.map(inspect,[next(q for q in rr if '/Study'+g+'/'in q[0])for g in 'BFN']))
    else:
        assert sys.argv[1]=='all'
        total=0
        with ThreadPoolExecutor(4)as pool:
            for j,n in enumerate(pool.map(acquire,rr)):
                total+=n
                if (j+1)%100==0:print('verified',j+1,total,flush=True)
        print('total',len(rr),total)


if __name__=='__main__':main()
