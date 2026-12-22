"""Independent check: ephemeral first 256 bytes of the upstream EDF plus
the entire clean release suffix must match the OpenNeuro DataLad digest.
Never persist or emit the original identifying header."""
import sys,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,pandas as pd
from event_designs import ROOT

def original(f,n):
    urls=['https://openneuro.org/crn/datasets/ds009152/snapshots/1.0.0/files/'+f.replace('/',':'),
              'https://s3.amazonaws.com/openneuro.org/ds009152/'+f]
    for i in range(5):
        try:
            with requests.get(urls[i%2],headers={'Range':'bytes=0-255','Accept-Encoding':'identity'},stream=True,timeout=(10,50))as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes 0-255/{n}':raise ValueError
                b=r.content
                if len(b)!=256 or int(b[184:192])!=256*(1+int(b[252:256])):raise ValueError
                return b
        except (requests.RequestException,ValueError):
            if i==4:raise ValueError('No independently bounded header')
            time.sleep(2**i)

def process(base,r):
    d=r.file.split('/')[0][4:]
    f=base/'ms'/('CMT-'+d)/r.file
    assert f.stat().st_size==r.bytes
    a=original(r.file,r.bytes)
    with f.open('rb')as h:
        b=h.read(256)
        assert b[:8]==a[:8] and b[184:]==a[184:]
        mach=hashlib.sha256(b)
        ref=hashlib.sha256(a)
        suffix=hashlib.sha256()
        while v:=h.read(2**20):
            mach.update(v);ref.update(v);suffix.update(v)
    if mach.hexdigest()!=r.clean_sha256 or ref.hexdigest()!=r.sha256:raise ValueError('Inspect payload divergence '+d)
    return dict(file=r.file,bytes=r.bytes,checked_suffix=r.bytes-256,identical_remainder=True,body_sha256=suffix.hexdigest())
def verify(base,ids):
    a=pd.read_csv(ROOT/'catalog/CMT_edf_ids.csv')
    out=base/'s250';out.mkdir(exist_ok=True)
    for x in ids.split(','):
        h=a[a.file.str.startswith('sub-'+x+'/')]
        assert len(h)>0
        with ThreadPoolExecutor(2)as pool:rows=list(pool.map(lambda r:process(base,r),h.itertuples()))
        pd.DataFrame(rows).to_csv(out/('p'+x+'.suffix'),index=False)
        print('independent suffix identity',x,len(rows))
if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2])
