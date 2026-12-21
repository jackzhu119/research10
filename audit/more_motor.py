"""S158. Pin source provenance and study events, excluding unrelated files."""
from pathlib import Path
import json,sys,re,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from external_sources import retrieve,save,ROOT
from nemar_screen import fetch,HOST
STUDY={'NET':('nm000305','v1.0.1','10.1038/s41597-026-08237-5','CC-BY-4.0'),
       'Brandl':('nm000329','v1.0.7','10.3389/fnins.2020.566147','CC-BY-NC-ND-4.0')}

def select(name,path):
    if path in ['README.md','dataset_description.json','sourcedata/README.md',
          'sourcedata/sourcedata_provenance.json']:return 'Meta'
    if path.startswith('sub-') and path.endswith('_events.tsv') and '/eeg/' in path:return 'Meta'
    if name=='NET':
        if not path.startswith('sourcedata/sub-') or '_task-MotorImageryRest_run-' not in path:return
        if path.endswith('_eeg.eeg'):return path.split('/')[1][-2:]
        if path.endswith(('_events.tsv','_eeg.vmrk','_eeg.vhdr','_channels.tsv','_eeg.json','_events.json')):return 'Meta'
    if name=='Brandl':
        g=re.fullmatch(r'sourcedata/pp(\d+)\.mat',path)
        if g:return g[1].zfill(2)
        if path=='sourcedata/mnt.mat':return 'Meta'

def pins(folder,name):
    ds,v,doi,lic=STUDY[name]
    prefix=HOST+ds+'/'+v+'/';f=folder/ds
    rows=json.loads(fetch(prefix+'manifest.json',f/'manifest.json'))
    task=[]
    for item in rows:
        path=item['path'];label=select(name,path)
        if label is None:continue
        assert not Path(path).is_absolute() and '..' not in Path(path).parts and item['bytes_url']==prefix+path
        method={'git':'gitblob','sha256':'sha256'}[item['checksum_algorithm']]
        if label!='Meta':assert method=='sha256'
        task.append(dict(dataset=name+'-'+label,file=path,bytes=int(item['size']),
          identity=method+':'+item['checksum'],url=item['bytes_url'],license=lic,reference=doi))
    assert len(task)==len({x['file'] for x in task})
    assert sum(not x['dataset'].endswith('Meta') for x in task)=={'NET':456,'Brandl':16}[name]
    dest=ROOT/'catalog'/('source_'+name+'.csv')
    if dest.exists():pd.testing.assert_frame_equal(pd.DataFrame(task),pd.read_csv(dest))
    else:save(dest,task)
    return task
def metadata(folder,name,workers):
    ds,v,doi,lic=STUDY[name]
    task=pins(folder,name)
    code=name+'-Meta'
    with ThreadPoolExecutor(workers) as pool:
        done=list(pool.map(retrieve,[(folder,t) for t in task if t['dataset']==code]))
    final={d['file']:d['sha256'] for d in done}
    m=json.load(open(folder/code/'dataset_description.json'))
    assert m['License']==lic and 'v'+m['Version']==v and any(doi.lower() in u['DOI'].lower() for u in m['SourceDatasets'])
    h=json.load(open(folder/code/'sourcedata/sourcedata_provenance.json'))
    upstream={'sourcedata/'+e['file']:e for e in h['files']}
    count=0
    for t in task:
        path=t['file']
        if not path.startswith('sourcedata/') or path.endswith('/sourcedata_provenance.json'):continue
        original=upstream[path]
        assert t['bytes']==original['bytes']
        assert original['sha256']==(final[path] if path in final else t['identity'][7:])
        count+=1
    print(name,len(done),sum(r['bytes'] for r in done),'upstream matches',count)
    save(ROOT/'catalog'/(name+'_metadata.csv'),[dict(file=x['file'],bytes=x['bytes'],sha256=x['sha256']) for x in done])
if __name__=='__main__':
    for name in sys.argv[2:]:metadata(Path(sys.argv[1]),name,7)
