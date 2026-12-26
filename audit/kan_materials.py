"""S353. Pin OSF task definitions. Read archive members as data, never run."""
import hashlib,json,requests,re,tarfile
from pathlib import Path
from replication_links import D,ROOT,BASE
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
OUT=BASE/'research/kan_materials'
def get(v):
    a=v['attributes'];name=a['name'];f=OUT/name
    assert re.fullmatch(r'kan-repl-exp-[123](-hun)?\.osexp',name)
    sha=a['extra']['hashes']['sha256']
    url=v['links']['download']
    assert re.fullmatch(r'https://osf.io/download/[a-z0-9]+/',url)
    if not f.exists():
        r=requests.get(url,timeout=60);r.raise_for_status()
        assert len(r.content)==a['size'] and hashlib.sha256(r.content).hexdigest()==sha
        f.write_bytes(r.content)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    if not tarfile.is_tarfile(f):
        assert name=='kan-repl-exp-1.osexp' and 'ProcStroop'in f.read_text('utf-8')
        f.with_suffix('.txt').write_bytes(f.read_bytes())
        return dict(name=name,sha256=sha,size=a['size'],url=url)
    with tarfile.open(f)as t:
        q=[z for z in t.getmembers()if z.isfile()and z.name.split('/')[-1]=='script.opensesame']
        assert len(q)==1 and q[0].size<5000000
        p=f.with_suffix('.txt');p.write_bytes(t.extractfile(q[0]).read())
    return dict(name=name,sha256=sha,size=a['size'],url=url)
def run():
    OUT.mkdir(exist_ok=True)
    a=json.loads((D/'zkm2a_files.dat').read_bytes())
    items=[u for u in a['data']if u['attributes']['name'].endswith('.osexp')]
    with ThreadPoolExecutor(3)as pool:b=pd.DataFrame(pool.map(get,items))
    b.to_csv(ROOT/'catalog/replication_KanMaterials.csv',index=False)
    print('scripts',len(b),b['size'].sum())
if __name__=='__main__':run()
