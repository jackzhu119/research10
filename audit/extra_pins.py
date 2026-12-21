"""S164. Retain actual source units including the compressed Tavakolan files."""
from pathlib import Path
from urllib.parse import unquote
import re,json,sys
from concurrent.futures import ThreadPoolExecutor
import requests,pandas as pd
from nemar_screen import ROOT,HOST,fetch
from external_sources import retrieve,save
STUDY={
 'Tava':('nm000151','v1.0.4','CC0-1.0','10.1371/journal.pone.0174161'),
 'ShinA':('nm000267','v1.2.0','GPL-3.0','10.1109/TNSRE.2016.2628057'),
 'Vagaja':('nm000292','v1.0.1','CC-BY-4.0','10.5281/zenodo.8086086')}
def selected(name,f):
    if f in ('README.md','dataset_description.json','CHANGES','LICENSE','sourcedata/README.md',
            'sourcedata/sourcedata_provenance.json'):return 0
    if f.startswith('sub-') and '/eeg/' in f and '_task-imagery_' in f:
        if f.endswith(('_events.tsv','_channels.tsv','_eeg.json','_eeg.vhdr','_eeg.vmrk')):return 0
    if name=='Tava':
        if m:=re.fullmatch(r'sourcedata/zenodo/18967205/P(\d+)\.zip',f):return int(m[1])
    if name=='ShinA':
        if m:=re.fullmatch(r'sourcedata/subject (\d+)/with occular artifact/(cnt|mrk)\.mat',f):
            return int(m[1]) if m[2]=='cnt' else 0
    if name=='Vagaja':
        if m:=re.fullmatch(r'sourcedata/(?:Control|Embodied)/SUB(\d+)/SUB\d+_MI\.(vhdr|vmrk|eeg)',f):
            return int(m[1]) if m[2]=='eeg' else 0

def plan(base,key):
    name,v,lic,doi=STUDY[key]
    prefix=HOST+name+'/'+v+'/'
    rows=json.loads(fetch(prefix+'manifest.json',base/name/'manifest.json'))
    meta=key+'-Meta'
    records=[];pins={}
    for x in rows:
        f=x['path'];n=selected(key,f)
        if f.startswith('sourcedata/'):pins[f]=x
        if n is None:continue
        assert unquote(x['bytes_url'])==prefix+f and '..' not in Path(f).parts
        h={'sha256':'sha256','git':'gitblob'}[x['checksum_algorithm']]
        if n:assert h=='sha256'
        records.append(dict(dataset=key+f'-{n:02}' if n else meta,file=f,bytes=x['size'],
               url=x['bytes_url'],identity=h+':'+x['checksum'],reference=doi,license=lic))
    assert len(records)==len({v['file'] for v in records})
    assert sum(x['dataset']!=meta for x in records)=={'Tava':12,'ShinA':29,'Vagaja':26}[key]
    with ThreadPoolExecutor(6) as ex:
        out=list(ex.map(retrieve,[(base,v) for v in records if v['dataset']==meta]))
    z=json.loads((base/meta/'dataset_description.json').read_bytes())
    assert z['License']==lic and 'v'+z['Version']==v and z['DatasetDOI']=='10.82901/nemar.'+name
    assert any(doi in str(a) for a in z['SourceDatasets'])
    info=json.loads((base/meta/'sourcedata/sourcedata_provenance.json').read_text())
    assert info['license']==lic
    lookup={v['file']:v['sha256'] for v in out}
    for row in info['files']:
        f='sourcedata/'+row['file'];p=pins[f]
        assert row['bytes']==p['size']
        if p['checksum_algorithm']=='sha256':assert row['sha256']==p['checksum']
        if f in lookup:assert lookup[f]==row['sha256']
    if key=='Tava':
        r=requests.get('https://zenodo.org/api/records/18967205',timeout=90);r.raise_for_status()
        zen=r.json()
        assert any(t['identifier']=='10.5061/dryad.6qs86' for t in zen['metadata']['related_identifiers'])
        rows=[]
        for x in sorted(zen['files'],key=lambda x:x['key']):
            rec=pins['sourcedata/zenodo/18967205/'+x['key']]
            assert x['size']==rec['size']
            rows.append(dict(file=x['key'],bytes=x['size'],publisher=x['checksum'],
                        sha256=rec['checksum'],host='10.5281/zenodo.18967205',source='10.5061/dryad.6qs86'))
        assert len(rows)==12
        save(ROOT/'catalog/Tava_registry.csv',rows)
    save(ROOT/'catalog'/(key+'_metadata.csv'),[dict(file=x['file'],bytes=x['bytes'],sha256=x['sha256']) for x in out])
    save(ROOT/'catalog'/('source_'+key+'.csv'),records)
    print(key,len(out),len(records)-len(out),sum(y['bytes'] for y in records),flush=True)
if __name__=='__main__':
    for key in sys.argv[2:]:plan(Path(sys.argv[1]),key)
