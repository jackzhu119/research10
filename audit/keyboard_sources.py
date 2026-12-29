"""S623-624. Pinned released keyboard studies only. No eye video or surveys."""
import json,sys,re,hashlib,time,zipfile,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import requests
import numpy as np
import pandas as pd
from external_sources import retrieve,checked
from event_designs import object_row
from score_literature import LOC
from first_order import BASE,ROOT,tab
from figshare_rsvp import items,HERE
from won_release import bounds,decode,check
from won_members import once

EYE=BASE/'s623source'
WON=BASE/'s624raw'
CODE='nm001449'
VERSION='v1.0.7'
PFX=f'https://data.nemar.org/{CODE}/{VERSION}/'
SHA='8d948eec37037238e39f4658029cf0d1a9701fc1d06a51b1d54936da39a12aaa'


def source_eye():
    m=(LOC/'m1449.json').read_bytes()
    assert hashlib.sha256(m).hexdigest()==SHA
    rows=[]
    for a in json.loads(m):
        name=a['path']
        if not name.startswith('sub-')or not name.endswith(('.bdf','_events.tsv','_eeg.json','_channels.tsv')):continue
        match=re.fullmatch(r'sub-(\d\d)/ses-(\d\d)/eeg/sub-\1_ses-\2_task-p300speller5l_(.*)',name)
        if not match:raise ValueError('Unknown file')
        r=object_row(a,PFX,'eye','10.82901/nemar.nm001449.v1.0.7','CC0-1.0')
        rows.append(dict(i=int(match[1]),visit=int(match[2]),kind=match[3],**r))
    t=pd.DataFrame(rows)
    assert len(t)==63*4 and t.i.nunique()==31 and t.file.is_unique
    assert t.groupby(['i','visit']).kind.nunique().eq(4).all()
    return t


def safe_download(job):
    for cycle in range(24):
        try:
            return retrieve(job)
        except requests.RequestException as problem:
            status=getattr(problem.response,'status_code',None)
            if cycle==23 or status not in (None,408,425,429,500,502,503,504):
                raise IOError(f'{type(problem).__name__} HTTP {status} during acquisition')from None
            time.sleep(min(25*(2**cycle),125))


def acquisitions_eye(group,n):
    t=source_eye()
    if group=='meta':
        t.to_csv(ROOT/'catalog'/'keyboard_eye.csv',index=False)
        u=t[t.kind!='eeg.bdf']
    else:
        lo,hi=map(int,group.split('-'));u=t[(t.kind=='eeg.bdf')&t.i.between(lo,hi)]
        assert u.i.nunique()==hi-lo+1
    jobs=[(EYE,q)for q in u.to_dict(orient='records')]
    with ThreadPoolExecutor(n)as pool:
        files=list(pool.map(safe_download,jobs))
    print('verified eye',group,len(files),int(u.bytes.sum()),flush=True)


def source_won():
    m=(HERE/'zip.json').read_bytes()
    old=pd.read_csv(ROOT/'results/S526/collection.csv').iloc[0]
    f=items()['Won2022_BIDS.zip']
    assert hashlib.sha256(m).hexdigest()==old.public_crc_manifest and f['size']==old.bids_size
    records=[]
    for a in json.loads(m):
        r=re.fullmatch(r'Won2022_BIDS/sub-(\d{3})/eeg/sub-\1_task-P300(train|test)run([1-4])_run-(\d+)_(.+)',a['path'])
        if not r:continue
        i,part,within,visit,target=r.groups()
        run=int(visit)
        assert run==int(within)+(5 if part=='train'else 7)
        records.append(dict(i=int(i),phase=part,visit=run,kind=target,**a))
    q=pd.DataFrame(records)
    assert len(q)==55*6*6 and q.path.is_unique and q.i.nunique()==55
    assert q.groupby(['i','visit']).kind.nunique().eq(6).all()
    return f,q


def wonpath(r):
    return WON/('%03d'%r['i'])/Path(r['path']).name


def fetch_won(job):
    source,g=job
    rows=g.to_dict(orient='records')
    need=[r for r in rows if not wonpath(r).is_file()]
    if need:
        lo=min(bounds(r)[0] for r in need);hi=max(bounds(r)[1] for r in need)
        if hi-lo>32*2**20:raise IOError('Unexpected archive span')
        for k in range(35):
            try:
                v=once(source,lo,hi)
                break
            except (IOError,requests.RequestException):
                if k==34:raise
                time.sleep(min(80,3*2**k))
        for r in need:
            a=decode(r,v[r['offset']-lo:])
            name=wonpath(r)
            name.parent.mkdir(exist_ok=True,parents=True)
            name.write_bytes(a)
    for r in rows:check(r,wonpath(r).read_bytes())
    return len(rows)


def acquire_won(group,n):
    s,t=source_won()
    lo,hi=map(int,group.split('-'));u=t[t.i.between(lo,hi)]
    assert u.i.nunique()==hi-lo+1
    if lo==hi==4:t.to_csv(ROOT/'catalog'/'keyboard_won.csv',index=False)
    blocks=[(s,w)for _,w in u.groupby(['i','visit'])]
    with ThreadPoolExecutor(n)as pool:w=list(pool.map(fetch_won,blocks))
    print('verified Won',group,sum(w),u.raw.sum(),flush=True)


if __name__=='__main__':
    mode,batch,n=sys.argv[1:]
    {'eye':acquisitions_eye,'won':acquire_won}[mode](batch,int(n))
