"""S151. Frozen public BIDS mirrors. Only selected trials and their metadata."""
from pathlib import Path
import json,re,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from nemar_screen import HOST,ROOT,fetch
from external_sources import retrieve,save
REF={'Damm':('on008446','v1.0.0','10.18112/openneuro.ds008446.v1.0.1'),
     'Sun':('on007221','v1.0.0','10.18112/openneuro.ds007221.v1.0.1'),
     'EyeME':('nm000227','v1.0.2','10.1038/s41597-025-04861-9')}

def selected(key,path):
    if path in ('README.md','dataset_description.json','CHANGES','sourcedata/README.md',
                'sourcedata/sourcedata_provenance.json'):return 'meta'
    if key=='EyeME':
        if re.fullmatch(r'sourcedata/S\d+/Sess\d+/ME\d+(?:bis)?\.bdf',path):return 'signal'
        if path.endswith('_annotations.json') and path.startswith('sourcedata/'):return 'meta'
    if not path.startswith('sub-') or '/eeg/' not in path:return
    if key=='Sun' and '_task-graz_' not in path:return
    if path.endswith(('_events.tsv','_channels.tsv','_eeg.json','_events.json','_eeg.vhdr','_eeg.vmrk')):return 'meta'
    if key in ('Damm','Sun') and path.endswith(('_eeg.eeg','_eeg.edf')):return 'signal'

def plan(folder,key):
    ds,ver,doi=REF[key];f=folder/ds
    prefix=HOST+ds+'/'+ver+'/'
    files=json.loads(fetch(prefix+'manifest.json',f/'manifest.json'))
    rows=[]
    for item in files:
        path=item['path'];kind=selected(key,path)
        if not kind:continue
        assert not Path(path).is_absolute() and '..' not in Path(path).parts
        assert item['bytes_url']==prefix+path
        method={'git':'gitblob','sha256':'sha256'}[item['checksum_algorithm']]
        if kind=='signal':assert method=='sha256'
        person=re.match(r'(?:sub-|sourcedata/S)(\d+)/',path)
        dataset=key+'-'+('Meta' if kind=='meta' else f'{int(person.group(1)):02}')
        rows.append(dict(dataset=dataset,file=path,bytes=int(item['size']),url=item['bytes_url'],
                 identity=method+':'+item['checksum'],reference=doi,license='CC0'))
    assert len(rows)==len({x['file'] for x in rows})
    rows=sorted(rows,key=lambda x:x['file'])
    path=ROOT/'catalog'/('source_'+key+'.csv')
    if path.exists():pd.testing.assert_frame_equal(pd.DataFrame(rows),pd.read_csv(path))
    else:save(path,rows)
    return rows

def get(folder,key,group,n=5):
    if group=='Meta':rows=plan(folder,key)
    else:rows=pd.read_csv(ROOT/'catalog'/('source_'+key+'.csv')).to_dict('records')
    code=key+'-'+group;r=[x for x in rows if x['dataset']==code]
    assert r
    with ThreadPoolExecutor(n) as pool:out=list(pool.map(retrieve,[(folder,v) for v in r]))
    print(code,len(out),sum(w['bytes'] for w in out),flush=True)
    if group=='Meta':
        f=folder/code
        u=json.loads((f/'dataset_description.json').read_text())
        ds,ver,doi=REF[key]
        assert u['License']=='CC0' and 'v'+u['Version']==ver
        assert u['DatasetDOI']=='10.82901/nemar.'+ds and any(doi in x['DOI'] for x in u['SourceDatasets'])
        if key=='EyeME':
            s=json.loads((f/'sourcedata/sourcedata_provenance.json').read_text())
            a={'sourcedata/'+x['file']:x for x in s['files']}
            assert s['license']=='CC0' and s['doi']==doi
            for x in rows:
                if x['file'] in a:
                    original=a[x['file']]
                    assert int(original['bytes'])==x['bytes']
                    identity=x['identity'] if x['dataset']!=code else 'sha256:'+hashlib.sha256((f/x['file']).read_bytes()).hexdigest()
                    assert 'sha256:'+original['sha256']==identity
        save(ROOT/'catalog'/(key+'_metadata.csv'),[dict(file=x['file'],bytes=x['bytes'],sha256=x['sha256']) for x in out])
if __name__=='__main__':get(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 5)
