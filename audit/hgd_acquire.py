"""S145. Freiburg High Gamma Dataset, original EDF only from NEMAR v1.0.3.
Not the separately converted BDF signals. Original scoring code is 1 right,
2 left, 3 rest, 4 feet. The BIDS derivative uses a different integer mapping.
"""
from pathlib import Path
import hashlib,json,sys,requests
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from external_sources import retrieve,ROOT

SOURCE='https://data.nemar.org/nm000172/v1.0.3/'
PIN='d95620a2469bc63caf652c0a2a5ecc62915ad351'
POINTER='https://raw.githubusercontent.com/nemarDatasets/nm000172/'+PIN+'/'
PROVENANCE='sourcedata/sourcedata_provenance.json'
ORDERS=('train','test')
def events(p,split):
    return f'sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-imagery_acq-{split}_run-{ORDERS.index(split)}_events.tsv'

def metadata(root):
    paths=[PROVENANCE,'sourcedata/README.md','dataset_description.json','README.md']
    paths+=[events(p,split) for p in range(1,15) for split in ORDERS]
    paths+=[events(1,'test').replace('events.tsv',k) for k in ['events.json','channels.tsv','eeg.json']]
    def witness(key):
        f=root/'metadata'/key;f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            r=requests.get(SOURCE+key,timeout=60);r.raise_for_status();f.write_bytes(r.content)
        direct=requests.get(POINTER+key,timeout=50)
        direct.raise_for_status()
        assert direct.content==f.read_bytes(),key
        return dict(file=key,bytes=f.stat().st_size,sha256=hashlib.sha256(direct.content).hexdigest())
    with ThreadPoolExecutor(5) as pool:m=list(pool.map(witness,paths))
    info=json.loads((root/'metadata'/PROVENANCE).read_text())
    assert info['license']=='CC-BY-4.0' and info['doi']=='10.1002/hbm.23730' and info['n_files']==28
    assert info['total_bytes']==sum(item['bytes'] for item in info['files'])==13752309450
    def pin(item):
        name=item['file'];p=int(item['subject'])
        assert name in (f'train/{p}.edf',f'test/{p}.edf')
        k='sourcedata/'+name
        r=requests.get(POINTER+k,timeout=45);r.raise_for_status()
        assert r.text.strip()==f"/annex/objects/SHA256E-s{item['bytes']}--{item['sha256']}.edf"
        return dict(dataset=f'HGD-{p:02}',file=name,bytes=item['bytes'],identity='sha256:'+item['sha256'],url=SOURCE+k)
    with ThreadPoolExecutor(5) as pool:items=list(pool.map(pin,info['files']))
    for file,rows in [('hgd_metadata',m),('source_HGD',items)]:
        path=ROOT/'catalog'/(file+'.csv')
        frame=pd.DataFrame(rows).sort_values('file').reset_index(drop=True)
        assert frame.file.is_unique
        if path.exists():pd.testing.assert_frame_equal(pd.read_csv(path),frame)
        else:frame.to_csv(path,index=False)
    print('verified metadata',len(m),len(items),info['total_bytes'])

def obtain(root,p):
    x=pd.read_csv(ROOT/'catalog/source_HGD.csv')
    todo=[(root/'raw',e) for e in x[x.dataset==f'HGD-{p:02}'].to_dict('records')]
    assert len(todo)==2
    with ThreadPoolExecutor(2) as ex:records=list(ex.map(retrieve,todo))
    print('HGD',p,len(records),sum(r['bytes'] for r in records))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    if sys.argv[2]=='meta':metadata(folder)
    else:obtain(folder,int(sys.argv[2]))
