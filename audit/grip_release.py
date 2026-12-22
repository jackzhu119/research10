"""OSF witnesses for S247. Use original version 1 and verify all objects."""
from pathlib import Path
import sys,json,re,hashlib
import requests,time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from external_sources import ROOT,checked,save

def plan(base):
    p=base/'research/grip'
    raw=json.loads((p/'files0.json').read_bytes())
    assert raw['links']['next'] is None
    rows=[]
    for o in raw['data']:
        f=o['attributes'];name=f['name']
        i=int(re.fullmatch('s_([0-9]+).mat',name)[1])
        assert f['current_version']==1
        rows.append(dict(dataset=f'GripMat-{i:02}',file=name,url=o['links']['download'],bytes=f['size'],
            identity='sha256:'+f['extra']['hashes']['sha256'],reference='10.17605/OSF.IO/RSV4Z',license='CC0-1.0'))
    rows.sort(key=lambda r:r['dataset'])
    assert [r['dataset']for r in rows]==[f'GripMat-{i:02}'for i in range(1,15)]
    out=ROOT/'catalog/source_GripMat.csv'
    if out.exists():pd.testing.assert_frame_equal(pd.read_csv(out),pd.DataFrame(rows))
    else:save(out,rows)
    return rows

def get(job):
    base,r=job
    f=base/r['dataset']/r['file'];f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():return checked(f,r)
    tmp=f.with_name('part-'+f.name)
    for trial in range(4):
        try:
            with requests.get(r['url'],stream=True,timeout=(20,150))as a:
                a.raise_for_status()
                with open(tmp,'wb')as g:
                    for b in a.iter_content(1024*1024):g.write(b)
            digest=checked(tmp,r)
            tmp.replace(f)
            return digest
        except (requests.RequestException,ValueError):
            if trial==3:raise
            time.sleep(2**trial)
def acquire(base,folder,ids):
    rows=plan(base)
    if ids=='plan':
        print(len(rows),sum(r['bytes']for r in rows));return
    q=[rows[int(i)-1]for i in ids.split(',')]
    with ThreadPoolExecutor(3)as pool:h=list(pool.map(get,[(folder,r)for r in q]))
    assert len(set(h))==len(q)
    print(len(q),sum(r['bytes']for r in q))
if __name__=='__main__':acquire(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
