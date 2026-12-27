"""S550. Validate and read a challenge-provided per-user MAT archive in memory."""
from pathlib import Path
import sys,json,hashlib,re,time,zipfile
from io import BytesIO
import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat
from first_order import BASE,ROOT,tab
from external_sources import retrieve,checked
from bciaut_reference import FOLDER,DOI

STAGE=BASE/'s550stage'
META=BASE/'s526meta'/'nm000210'
OUT=BASE/'s550out'
ID='BCIAUT'
ZIP=STAGE/ID


def manifest():
    data=json.loads((FOLDER/'release.json').read_text())
    registry=data['metadata']
    assert data['doi']=='10.5281/zenodo.19005186'
    assert registry['license']['id']=='cc-by-4.0'
    assert registry['related_identifiers'][0]['identifier']==DOI
    v=[dict(dataset=ID,doi=data['doi'],license='CC-BY-4.0',file=r['key'],bytes=r['size'],
            identity=r['checksum'],url=r['links']['self'])for r in data['files']]
    v=sorted(v,key=lambda d:d['file'])
    assert [r['file']for r in v]==[f'SBJ{j:02d}.zip' for j in range(1,16)]
    assert all(r['identity'].startswith('md5:') for r in v)
    return v


def acquire(p):
    row=manifest()[p-1]
    f=ZIP/row['file']
    for i in range(9):
        try:
            r=retrieve((STAGE,row))
            print('source_verified',p,r['bytes'],r['sha256'],flush=True)
            return f,r
        except (requests.RequestException,IOError,ValueError)as e:
            print('source_retry',p,i,type(e).__name__,str(e).split(' for url')[0][:76],flush=True)
            if i==8:raise RuntimeError('Zenodo retrieval failed')from None
            time.sleep(min(180,12*(i+1)))


def preview():
    f,row=acquire(1)
    with zipfile.ZipFile(f)as z:
        h=z.namelist()
        print('members',len(h),h[:14])
        key=next(r for r in h if r.lower().endswith('traindata.mat'))
        a=loadmat(BytesIO(z.read(key)))
        print({k:(v.shape,str(v.dtype))for k,v in a.items()if not k.startswith('_')})
        for r in sorted(h):
            if r.lower().endswith('.txt')and 'S01/'in r:
                print(r,z.read(r)[:60])


if __name__=='__main__':
    if len(sys.argv)==1:preview()
    else:
        for p in map(int,sys.argv[1:]):acquire(p)
