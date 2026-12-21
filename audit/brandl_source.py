"""Check DepositOnce 10.14279/depositonce-9827.2 against the public archive.

Call with a staging base containing Brandl-Meta. The first 15 subjects were
already preserved as mirror files. Unlink only fresh, verified duplicate
copies created by this run. Keep all genuinely new source bytes separately.
"""
from pathlib import Path
import hashlib,sys,json
from concurrent.futures import ThreadPoolExecutor
import requests
from external_sources import retrieve,save
from nemar_screen import ROOT

URL='https://api-depositonce.tu-berlin.de/server/api/core/'
COL='8418dab7-f34a-44d2-a2c5-a9b2e13d2b75'
def plan(base):
    r=requests.get(URL+'bundles/'+COL+'/bitstreams?size=100',timeout=60)
    r.raise_for_status()
    z=r.json()
    assert z['page']['totalElements']==20
    out=[]
    for a in z['_embedded']['bitstreams']:
        assert a['checkSum']['checkSumAlgorithm']=='MD5'
        out.append(dict(dataset='Berlin',file=a['name'],bytes=a['sizeBytes'],
              identity='md5:'+a['checkSum']['value'],url=URL+'bitstreams/'+a['uuid']+'/content',
              reference='10.14279/depositonce-9827.2'))
    assert {a['file'] for a in out}=={'pp%d.mat'%i for i in range(1,17)}|{'mnt.mat','bands.mat','ivals.mat','README.md'}
    rows=json.loads((base/'Brandl-Meta/sourcedata/sourcedata_provenance.json').read_text())['files']
    ref={v['file']:v for v in rows}
    def get(row):
        name=row['file'];mirror=ref[name]
        src=base/'Berlin'/name;fresh=not src.exists()
        v=retrieve((base,row))
        if name=='pp16.mat':
            assert src.stat().st_size==688791303 and mirror['bytes']==644087808
            with src.open('rb') as f:
                m=hashlib.sha256();remain=mirror['bytes']
                while remain:
                    b=f.read(min(2**20,remain))
                    assert b
                    remain-=len(b);m.update(b)
                assert m.hexdigest()==mirror['sha256']
            outcome='exact_prefix'
        else:
            assert row['bytes']==mirror['bytes'] and v['sha256']==mirror['sha256']
            outcome='identical'
            if fresh and name.startswith('pp'):src.unlink()
        return dict(**v,mirror_bytes=mirror['bytes'],mirror_sha256=mirror['sha256'],mirror_check=outcome)
    n=[v for v in out if v['file']=='pp16.mat' or not v['file'].startswith('pp')]
    with ThreadPoolExecutor(3) as pool:
        records=list(pool.map(get,n))
        save(ROOT/'catalog/source_Berlin.csv',records)
        if len(sys.argv)>2 and sys.argv[2]=='complete':
            records.extend(pool.map(get,[a for a in out if a not in n]))
            save(ROOT/'results/S158/Brandl_primary.csv',records)
    print('Verified',len(records),sum(x['bytes'] for x in records))
if __name__=='__main__':plan(Path(sys.argv[1]))
