"""Won RSVP only. No questionnaire, behavior or unrelated resting-state sessions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,io,zlib,json,sys,struct,hashlib,re
import pandas as pd
from figshare_rsvp import items,read_part,HERE
from clinical_sources import rows
from first_order import BASE,ROOT,tab
from external_sources import retrieve
from typing_packets import digest
from appliance_source import readgit
from clinical_sources import REVIEW

OUT=BASE/'s528original'
ALT=BASE/'s528secondary'


def roster():
    blob=(HERE/'zip.json').read_bytes()
    source=items()['Won2022_BIDS.zip']
    pub=pd.read_csv(ROOT/'results/S526/collection.csv').iloc[0]
    assert hashlib.sha256(blob).hexdigest()==pub.public_crc_manifest and pub.bids_size==source['size']
    z=json.loads(blob)
    n={}
    for r in z:
        m=re.fullmatch(r'Won2022_BIDS/sub-(\d{3})/eeg/sub-\1_task-RSVPtask_run-3_(.+)',r['path'])
        if m:n.setdefault(int(m[1]),[]).append(r)
    assert sorted(n)==list(range(1,56))and all(len(x)==6 for x in n.values())
    return source,n


def bounds(r):
    return r['offset'],r['offset']+r['packed']+len(r['path'].encode())+512


def check(r,b):
    assert len(b)==r['raw']and zlib.crc32(b)==r['crc']
    return hashlib.sha256(b).hexdigest()


def decode(r,b):
    if b[:4]!=b'PK\x03\x04':raise ValueError('missing local header')
    v=struct.unpack_from('<HH',b,26)
    assert b[30:30+v[0]].decode()==r['path']
    off=30+sum(v)
    assert off<=512+len(r['path'].encode())
    u=b[off:off+r['packed']]
    if r['method']==8:u=zlib.decompress(u,-15)
    elif r['method']!=0:raise ValueError('unexpected compression')
    check(r,u)
    return u


def acquire(job):
    source,k,listings=job
    folder=OUT/f'case{k:03d}'
    folder.mkdir(exist_ok=True,parents=True)
    need=[q for q in listings if not (folder/Path(q['path']).name).exists()]
    if need:
        start=min(bounds(q)[0]for q in need)
        stop=max(bounds(q)[1]for q in need)
        if stop-start>40*1024**2:raise ValueError('nonlocal records')
        size=6*1024**2
        chunk=b''.join(read_part(source,i,min(stop,i+size))for i in range(start,stop,size))
        for q in need:
            u=decode(q,chunk[q['offset']-start:])
            (folder/Path(q['path']).name).write_bytes(u)
    return [dict(who=k,**q,sha256=check(q,(folder/Path(q['path']).name).read_bytes()))for q in listings]


def second():
    k='nm001642'
    a=[v for v in rows(k)if 'task-rsvp'in v['file']and v['file'].endswith(('.eeg','.vmrk','.vhdr','_events.tsv','_channels.tsv','_eeg.json'))]
    assert len(a)==6
    ALT.mkdir(exist_ok=True)
    g=[v for v in a if v['identity'].startswith('gitblob:')]
    readgit(ALT/k,k,REVIEW[k][0],g)
    for q in a:
        if not q['identity'].startswith('gitblob:'):retrieve((ALT,q))


def run(first=False):
    doc,n=roster()
    if first:
        print('pilot',len(acquire((doc,4,n[4]))),flush=True)
        second()
        return
    tasks=[(doc,k,v)for k,v in n.items()]
    data=[]
    with ThreadPoolExecutor(4)as pool:
        for i,out in enumerate(pool.map(acquire,tasks),1):
            data.extend(out)
            if i%10==0:print('acquired',i,flush=True)
    assert len(data)==330
    pd.DataFrame(data).to_csv(OUT/'selected.csv',index=False)
    second()
    records=[]
    for name,files in [('figshare',list(OUT.glob('case*/*'))),('mirror',list((ALT/'nm001642').rglob('sub-*.*')))]:
        records.append(dict(source=name,**digest(files)))
    tab(528,'objects',records)
    print(records)


if __name__=='__main__':run('--pilot'in sys.argv)
