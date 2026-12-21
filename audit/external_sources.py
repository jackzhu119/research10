"""Acquire pinned scientific releases. Validate publisher identity before decoding."""
from pathlib import Path
import json,csv,hashlib,sys,time,requests,zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
ROOT=Path(__file__).resolve().parents[1]
LEDGER=ROOT/'catalog/external_pins.csv'
RELEASES={'Farabbi':5882500,'HUST':23093818,'Kodera':7893847,'IMU':20421767}
REV='e60d6a740395cdedb18a621b8457aaf29f54037c'
HF='Jiaheng-Wang/ZJU-MI-EEG'
def manifest(folder):
    result=[]
    def item(key,ref,license,file,link,n,identity):
        if Path(file).is_absolute() or '..' in Path(file).parts or not link.startswith('https://'):raise ValueError
        result.append(dict(dataset=key,reference=ref,license=license,file=file,url=link,bytes=int(n),identity=identity))
    for ds,ident in RELEASES.items():
        src=json.loads((folder/('ze'+str({7893847:7893846}.get(ident,ident)))).read_text())
        assert src['id']==ident and src['metadata']['license']['id']=='cc-by-4.0'
        for f in src['files']:
            item(ds,src['doi'],'CC-BY-4.0',f['key'],f['links']['self'],f['size'],f['checksum'])
    src=json.loads((folder/'als').read_text())
    assert src['version']==1 and src['license']['name']=='CC BY 4.0'
    for f in src['files']:item('Patel',src['doi'],'CC-BY-4.0',f['name'],f['download_url'],f['size'],'md5:'+f['computed_md5'])
    meta=json.loads((folder/'hf10').read_text())
    assert meta['sha']==REV and meta['cardData']['license']=='odc-by'
    src=json.loads((folder/'hf11').read_text())
    for f in src:
        if f['type']!='file':continue
        path=f['path']
        assert path.startswith('MI4/')
        digest='sha256:'+f['lfs']['oid'] if 'lfs' in f else 'gitblob:'+f['oid']
        item('ZJU','10.1109/TNSRE.2025.3591254','ODC-BY',path[4:],
            'https://huggingface.co/datasets/'+HF+'/resolve/'+REV+'/'+quote(path),f['size'],digest)
    return sorted(result,key=lambda r:(r['dataset'],r['file']))

def save(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def checked(path,row):
    method,h=row['identity'].split(':')
    if path.stat().st_size!=int(row['bytes']):raise ValueError('Unexpected object size')
    if method=='gitblob':
        got=hashlib.sha1(b'blob '+str(row['bytes']).encode()+b'\0'+path.read_bytes()).hexdigest()
    else:
        with path.open('rb') as f:got=hashlib.file_digest(f,method).hexdigest()
    if got!=h:raise ValueError('Object differs from pin '+row['file'])
    if path.suffix.lower() in ('.npz','.zip'):
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:raise ValueError('Archive integrity failure')
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def retrieve(job):
    base,row=job
    size=int(row['bytes']);path=base/row['dataset']/row['file']
    if path.exists():return dict(**row,sha256=checked(path,row))
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_name('part-'+path.name)
    n=temp.stat().st_size if temp.exists() else 0
    if n>size:raise ValueError('Invalid download length')
    with requests.Session() as client:
        while n<size:
            last=min(n+32*2**20,size)-1
            for k in range(6):
                try:
                    headers={'Accept-Encoding':'identity','Range':f'bytes={n}-{last}'}
                    url=row['url']
                    if k%2 and 'zenodo.org/api/' in url:url=url.replace('/api/records/','/records/').removesuffix('/content')
                    r=client.get(url,headers=headers,timeout=(18,115),stream=True)
                    with r:
                        if r.status_code==429:
                            if k==5:r.raise_for_status()
                            time.sleep(int(r.headers.get('Retry-After','60')));continue
                        r.raise_for_status()
                        if r.status_code==206 and r.headers.get('Content-Range')!=f'bytes {n}-{last}/{size}':
                            raise ValueError('Range mismatch')
                        if r.status_code==200 and not (n==0 and last+1==size):raise ValueError('Server did not honor range')
                        data=r.content
                    if len(data)!=last+1-n:raise ValueError('Unexpected byte count')
                    break
                except (requests.RequestException,ValueError):
                    if k==5:raise
                    time.sleep(2**k)
            with temp.open('ab') as f:f.write(data)
            n+=len(data)
    sha=checked(temp,row)
    temp.replace(path)
    return dict(**row,sha256=sha)

def get(base,name,workers):
    with LEDGER.open() as f:rows=[r for r in csv.DictReader(f) if r['dataset']==name]
    with ThreadPoolExecutor(workers) as pool:out=list(pool.map(retrieve,[(base,r) for r in rows]))
    save(ROOT/'catalog'/('source_'+name+'.csv'),out)
    print('verified',name,len(out),sum(int(r['bytes']) for r in out),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='plan':save(LEDGER,manifest(Path(sys.argv[2])))
    else:get(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
