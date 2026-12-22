"""S239. OSF source files pinned by provider SHA-256. No execution of source code."""
from pathlib import Path
import sys
import json
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
import requests,pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def get(path,url,size=None,digest=None):
    for tries in range(4):
        try:
            if path.exists():
                b=path.read_bytes()
            else:
                r=requests.get(url,timeout=(12,60))
                r.raise_for_status()
                b=r.content
            if size is not None and len(b)!=size:raise ValueError('byte mismatch')
            if digest is not None and hashlib.sha256(b).hexdigest()!=digest:raise ValueError('sha256 mismatch')
            if not path.exists():path.write_bytes(b)
            return b
        except requests.RequestException:
            if tries==3:raise
            time.sleep(2**tries)
def download(base,meta_only=False):
    p=base/'research/human';p.mkdir(exist_ok=True,parents=True)
    rows=[]
    for node in ('xwzup','sygdu'):
        h='https://api.osf.io/v2/nodes/'+node+'/'
        a=json.loads(get(p/(node+'.json'),h))['data']
        url=a['relationships']['license']['links']['related']['href']
        license=json.loads(get(p/'license.json',url))['data']
        assert license['id']==a['relationships']['license']['data']['id']
        assert license['attributes']['name']=='CC-By Attribution 4.0 International'
        def listing(ref,tag):
            v=json.loads(get(p/(node+'_'+tag+'.json'),ref))
            assert not v['links']['next'] and len(v['data'])==v['links']['meta']['total']
            for q in v['data']:
                u=q['attributes']
                if u['kind']=='folder':
                    listing(q['relationships']['files']['links']['related']['href'],u['name']);continue
                assert u['kind']=='file'
                part=u['materialized_path'].lstrip('/')
                if '..' in Path(part).parts:raise ValueError
                rows.append(dict(node=node,file=part,version=u['current_version'],modified=u['date_modified'],
                    license=license['attributes']['name'],size=u['size'],sha256=u['extra']['hashes']['sha256'],
                    url=q['links']['download']))
        listing(h+'files/osfstorage/','files_osfstorage')
    d=pd.DataFrame(rows);out=ROOT/'catalog/source_ChoiceRNG.csv'
    if out.exists():pd.testing.assert_frame_equal(pd.read_csv(out),d)
    else:d.to_csv(out,index=False)
    def job(row):
        if meta_only and row['file'].endswith('.csv'):return
        f=p/row['node']/row['file']
        f.parent.mkdir(parents=True,exist_ok=True)
        get(f,row['url'],row['size'],row['sha256'])
    with ThreadPoolExecutor(3)as ex:list(ex.map(job,rows))
    print(len(rows),d['size'].sum(),meta_only)
if __name__=='__main__':download(Path(sys.argv[1]),'meta' in sys.argv)
