"""S265/266. Independently pinned NEMAR derivative and author virtual glove."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,json,sys,time,hashlib,requests
import pandas as pd
from external_sources import ROOT,checked,retrieve
from motion_release import HOST,object_row

def derivative(base):
    record=pd.read_csv(ROOT/'catalog/kinematic_candidates.csv').set_index('dataset').loc['nm000293']
    d=(base/'research/nemar/kinematics/nm000293/manifest.json').read_bytes()
    assert hashlib.sha256(d).hexdigest()==record.manifest_sha256
    pre=HOST+'nm000293/v1.0.0/'
    rows=[object_row(r,pre,'Moving-Derivative','10.82901/nemar.nm000293',record.license)
           for r in json.loads(d)if r['path'].endswith('_eeg.edf')]
    assert len(rows)==11
    with ThreadPoolExecutor(5)as pool:assets=list(pool.map(retrieve,[(base/'ms',r)for r in rows]))
    verify_table('Moving_derivative.csv',assets)
    print('Derivative',len(rows),sum(int(a['bytes'])for a in assets),flush=True)

def verify_table(name,rows):
    f=ROOT/'catalog'/name;t=pd.DataFrame(rows)
    if f.exists():pd.testing.assert_frame_equal(pd.read_csv(f),t)
    else:t.to_csv(f,index=False)

def ranges(p,row,n=4):
    """Download only the named public file in disjoint byte ranges, then check publisher digest."""
    if p.exists():return checked(p,row)
    p.parent.mkdir(exist_ok=True,parents=True)
    size=row['bytes']
    temp=p.with_name('part-'+p.name)
    fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    os.ftruncate(fd,size)
    def part(offset):
        end=min(offset+32*2**20,size)-1
        for attempt in range(6):
            try:
                link=row['url']
                if attempt%2:link=link.replace('/api/records/','/records/').removesuffix('/content')
                hdr={'Range':f'bytes={offset}-{end}','Accept-Encoding':'identity'}
                with requests.get(link,headers=hdr,stream=True,timeout=(30,150))as r:
                    if r.status_code==429:
                        if attempt==5:r.raise_for_status()
                        time.sleep(int(r.headers.get('Retry-After','60')));continue
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {offset}-{end}/{size}':
                        raise ValueError('unexpected range')
                    buf=r.content
                if len(buf)!=end-offset+1:raise ValueError('short chunk')
                if os.pwrite(fd,buf,offset)!=len(buf):raise IOError
                return len(buf)
            except (requests.RequestException,ValueError):
                if attempt==5:raise
                time.sleep(2**attempt)
    try:
        with ThreadPoolExecutor(n)as pool:total=sum(pool.map(part,range(0,size,32*2**20)))
    finally:os.close(fd)
    assert size==total
    sha=checked(temp,row)
    temp.replace(p)
    return sha

def original(base):
    j=json.loads((base/'research/s264/zenodo.json').read_bytes())
    assert j['doi']=='10.5281/zenodo.12804784' and j['metadata']['license']['id']=='cc-by-4.0'
    a=next(k for k in j['files']if k['key']=='virtual_glove.rar')
    assert a['checksum']=='md5:5b8de152cc17ea6068f4d8deda2870e9' and a['size']==2348701074
    row=dict(dataset='Moving-Glove',reference=j['doi'],license='CC-BY-4.0',file=a['key'],
             url='https://zenodo.org/api/records/12804784/files/virtual_glove.rar/content',
             bytes=a['size'],identity=a['checksum'])
    sha=ranges(base/'ms'/row['dataset']/row['file'],row)
    verify_table('Moving_glove.csv',[dict(**row,sha256=sha)])
    print('Verified glove',a['size'],sha,flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1])
    derivative(base)
    original(base)
