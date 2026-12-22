"""S216. Check releases of the same experiment and acquire public physiology."""
import sys,hashlib,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from event_designs import ROOT,HOST,object_row
from external_sources import retrieve,save
from nemar_screen import fetch

RELEASE={
 'MI':('nm000265','v1.0.3','854413f67bb25349f9251f4e58b0b1189026d5b705ea851ae6b69e3e93550b12'),
 'ME':('nm000227','v1.0.2','9c48dac7f107476be82bb9cc978e3e512d75b46c5e929e147fd2a1f76b2cb175')}
DOI='10.1038/s41597-025-04861-9'
TABLE=ROOT/'catalog'/'source_Eye216.csv'

def key(study,name):
    if study=='MI':
        if name in ['README.md','dataset_description.json','sourcedata/README.md','sourcedata/sourcedata_provenance.json']:return 'Eye216-MI'
        if name.startswith('sub-') and name.endswith(('_events.tsv','_channels.tsv','_eeg.json')):return 'Eye216-MI'
    m=re.fullmatch(r'sourcedata/S(\d\d)/Sess(\d\d)/'+study+r'\d+(?:bis)?(\.bdf|_annotations.json|_sync.csv|_tobii.csv)',name)
    if not m:return
    stem=m[1];ext=m[3];n=int(stem)
    if ext=='_annotations.json':return 'Eye216-MI' if study=='MI' else 'EyeME-Meta'
    if ext=='_sync.csv':return 'Sync216-'+study
    if ext=='_tobii.csv':return 'Tobii-'+study+'-'+stem
    return ('EyeMI-' if study=='MI' else 'EyeME-')+stem

def sources(d):
    rows=[]
    for st,(ds,ver,sha) in RELEASE.items():
        pre=HOST+ds+'/'+ver+'/'
        src=fetch(pre+'manifest.json',d/'Release216'/ds/'manifest.json')
        if hashlib.sha256(src).hexdigest()!=sha:raise ValueError('Unexpected manifest')
        entries=json.loads(src)
        for item in entries:
            group=key(st,item['path'])
            if group:rows.append(object_row(item,pre,group,DOI,'CC0'))
    frame=pd.DataFrame(rows)
    assert not frame.duplicated(['dataset','file']).any()
    for ext in ['.bdf','_annotations.json','_sync.csv','_tobii.csv']:
        t=frame.loc[frame.file.str.endswith(ext)]
        assert len(t)==126 and t.identity.nunique()==126
    old=pd.read_csv(ROOT/'catalog/source_EyeME.csv')
    t=frame[frame.dataset.str.startswith('EyeME-')].reset_index(drop=True)
    pd.testing.assert_frame_equal(t,old[old.file.isin(t.file)][t.columns].reset_index(drop=True))
    if TABLE.exists():pd.testing.assert_frame_equal(frame,pd.read_csv(TABLE))
    else:save(TABLE,rows)
    return rows

def acquire(d,groups,n=6):
    if groups=='meta':items=sources(d);groups=['Eye216-MI']
    else:items=pd.read_csv(TABLE).to_dict('records');groups=groups.split(',')
    rows=[i for i in items if i['dataset'] in groups]
    if not rows or set(groups)!={i['dataset'] for i in rows}:raise ValueError(groups)
    with ThreadPoolExecutor(n) as pool:done=list(pool.map(retrieve,[(d,i) for i in rows]))
    if 'Eye216-MI' in groups:
        root=d/'Eye216-MI'
        meta=json.loads((root/'dataset_description.json').read_text())
        assert meta['License']=='CC0' and meta['Version']=='1.0.3'
        if DOI not in json.dumps(meta):raise ValueError('Reference')
        table=[dict(file=v['file'],bytes=v['bytes'],sha256=v['sha256']) for v in done if v['dataset']=='Eye216-MI']
        path=ROOT/'catalog/Eye216_metadata.csv'
        if path.exists():pd.testing.assert_frame_equal(pd.DataFrame(table),pd.read_csv(path))
        else:save(path,table)
    print('received',len(done),sum(a['bytes'] for a in done),groups[0],groups[-1],flush=True)

def validate(d,old):
    table=pd.read_csv(TABLE)
    for st,base,meta in [('MI',d/'Eye216-MI','Eye216'),('ME',old/'EyeME-Meta','EyeME')]:
        v=json.loads((base/'sourcedata/sourcedata_provenance.json').read_text())
        assert v['license']=='CC0' and v['doi']==DOI
        prov={'sourcedata/'+i['file']:i for i in v['files']}
        extra=pd.read_csv(ROOT/'catalog'/(meta+'_metadata.csv')).set_index('file')
        seen=0
        for a in table.itertuples():
            if a.file not in prov:continue
            it=prov[a.file]
            sha=('sha256:'+extra.loc[a.file,'sha256']) if a.identity.startswith('gitblob:') else a.identity
            assert sha=='sha256:'+it['sha256'] and it['bytes']==a.bytes
            seen+=1
        assert seen==252
        print(st,seen,'source hashes checked against provenance')
if __name__=='__main__':
    if sys.argv[2]=='check':validate(Path(sys.argv[1]),Path(sys.argv[3]))
    else:acquire(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
