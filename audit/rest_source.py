"""Pin only EEG and technical metadata from Chenot et al. No behavioral task files."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re,sys,json,hashlib
import pandas as pd
from nemar_screen import fetch,ROOT,HOST
from external_sources import retrieve,save
PREFIX=HOST+'on005305/v1.0.0/'
DOI='10.18112/openneuro.ds005305.v1.0.1'
PLAN=ROOT/'catalog/source_Rest.csv'
META={'README.md','dataset_description.json','CHANGES','task-restingstate_events.json'}
PAT=r'sub-(\d{3})/eeg/sub-\1_task-restingstate_(eeg\.fdt|eeg\.set|eeg\.json|channels\.tsv|coordsystem\.json|electrodes\.tsv|events\.tsv)'

def records(folder):
    data=fetch(PREFIX+'manifest.json',folder/'on005305/manifest.json')
    print('manifest',hashlib.sha256(data).hexdigest(),flush=True)
    rows=[]
    for item in json.loads(data):
        name=item['path']
        g=re.fullmatch(PAT,name)
        if not g and name not in META:continue
        assert item['bytes_url']==item['url']==PREFIX+name
        method={'git':'gitblob','sha256':'sha256'}[item['checksum_algorithm']]
        if name.endswith(('.set','.fdt')):assert method=='sha256'
        group='Meta' if not name.endswith('.fdt') else f'{(int(g[1])-1)//33+1:02}'
        rows.append(dict(dataset='Rest-'+group,file=name,bytes=item['size'],url=PREFIX+name,
            identity=method+':'+item['checksum'],reference=DOI,license='CC0'))
    rows=sorted(rows,key=lambda x:x['file'])
    assert len(rows)==len(set(v['file'] for v in rows))==165*7+len(META)
    assert len(set(v['identity'] for v in rows if v['file'].endswith('.fdt')))==165
    if PLAN.exists():pd.testing.assert_frame_equal(pd.read_csv(PLAN),pd.DataFrame(rows))
    else:save(PLAN,rows)
    return rows

def acquire(folder,group,n):
    rows=records(folder)
    keys=[z for z in rows if z['dataset']=='Rest-'+group]
    assert keys
    with ThreadPoolExecutor(n) as pool:r=list(pool.map(retrieve,[(folder,v) for v in keys]))
    if group=='Meta':
        j=json.loads((folder/'Rest-Meta/dataset_description.json').read_text())
        assert j['DatasetDOI']=='10.82901/nemar.on005305' and j['License']=='CC0'
        assert j['Version']=='1.0.0' and j['SourceDatasets'][0]['DOI']=='doi:'+DOI
        save(ROOT/'catalog/Rest_metadata.csv',[dict(file=v['file'],bytes=v['bytes'],sha256=v['sha256']) for v in r])
    print('verified',group,len(r),sum(v['bytes'] for v in r))

if __name__=='__main__':acquire(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
