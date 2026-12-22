"""S188. Validate original archive as a single object, then each EDF internally."""
from pathlib import Path
import sys,hashlib,json,zipfile,re
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from external_sources import checked,save,ROOT
from nemar_screen import fetch,HOST

def get_chunk(args):
    import requests,time
    url,start,last,size=args
    for i in range(5):
        try:
            headers={'Range':f'bytes={start}-{last}','Accept-Encoding':'identity'}
            with requests.get(url,headers=headers,timeout=(15,95),stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers['Content-Range']!=f'bytes {start}-{last}/{size}':raise ValueError
                data=r.content
                if len(data)!=last-start+1:raise ValueError
                return start,data
        except (requests.RequestException,ValueError,KeyError):
            if i==4:raise
            time.sleep(2**i)

def acquire(base,kind,workers):
    version=json.loads((base/'designs/Yang/source.json').read_text())
    rec,=[x for x in version['files'] if x['name']==kind+'.zip']
    assert rec['supplied_md5']==rec['computed_md5']
    size=rec['size'];name=rec['name']
    d=base/('Fine-'+kind);d.mkdir(exist_ok=True)
    dst=d/name;tmp=d/(name+'.tmp')
    item=dict(dataset='Fine-'+kind,file=name,url=rec['download_url'],bytes=size,
         reference=version['doi'],identity='md5:'+rec['computed_md5'])
    if not dst.exists():
        step=16*2**20
        start=tmp.stat().st_size if tmp.exists() else 0
        jobs=[(rec['download_url'],i,min(i+step,size)-1,size) for i in range(start,size,step)]
        with ThreadPoolExecutor(workers) as pool,tmp.open('ab') as f:
            for j,b in pool.map(get_chunk,jobs):
                assert j==f.tell()
                f.write(b)
        assert tmp.stat().st_size==size
        with tmp.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==rec['computed_md5']
        tmp.replace(dst)
    item['sha256']=checked(dst,item)
    with zipfile.ZipFile(dst) as z:
        print(name,item['sha256'],len(z.infolist()),flush=True)
        print([x.filename for x in z.infolist() if not x.is_dir()][:2])
    path=ROOT/'catalog'/('source_Fine_'+kind+'.csv')
    if path.exists():pd.testing.assert_frame_equal(pd.read_csv(path),pd.DataFrame([item]))
    else:save(path,[item])
if __name__=='__main__':acquire(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
