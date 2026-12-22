"""Pinned native sources and non-demographic metadata for independent validation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,hashlib,re
import pandas as pd
from event_designs import ROOT,HOST,object_row
from external_sources import retrieve,save
from nemar_screen import fetch
SOURCES={'Prehension':('nm001341','10.17605/OSF.IO/RSV4Z'),
         'CMT':('on009152','10.18112/openneuro.ds009152.v1.0.0'),
         'Kinematic':('nm000162','10.1088/1741-2552/ada0ea'),
         'Moving':('nm000293','10.3390/s24165207')}
def part(study,f):
    if f in ['README.md','CHANGES','LICENSE','dataset_description.json','events.json','datacite.yml',
              'sourcedata/README.md','task-cmt_beh.json','task-cmt_eeg.json',
              'sourcedata/cursor_and_eyetracking/task-cmt_samples.json',
              'code/BNCI2025_001.metadata.yaml','code/MOVING2024.metadata.yaml']:return 'Meta'
    if study=='Prehension' and f.startswith('sub-') and '/eeg/' in f:
        if f.endswith('_eeg.eeg'):
            return ('Rest'if '_task-rest_'in f else '')+f.split('/')[0][4:]
        if f.endswith(('.vhdr','.vmrk','.json','.tsv')):return 'Meta'
    if study=='CMT':
        if f.endswith('_beh.tsv'):return 'Behavior'
        if f.endswith('_samples.csv'):return 'Gaze'+re.search(r'/sub-(\d+)/',f)[1]
        if f.endswith('_eeg.edf'):return f.split('/')[0][4:]
    if study=='Kinematic':
        if f.endswith('.set'):return 'Headers'
        if f.endswith('.fdt'):return f.split('/')[1][1:]
        if f.startswith('sub-') and f.endswith(('_events.tsv','_channels.tsv','_eeg.json','_events.json')):return 'Meta'
    if study=='Moving':
        if f.startswith('sourcedata/edf/')and f.endswith('.edf'):return 'Original'
        if f.startswith('sub-')and f.endswith(('_events.tsv','_eeg.json','_channels.tsv')):return 'Meta'
def plan(base,study):
    ds,ref=SOURCES[study]
    row=pd.read_csv(ROOT/'catalog/kinematic_candidates.csv').set_index('dataset').loc[ds]
    pre=HOST+ds+'/'+row.version+'/'
    raw=fetch(pre+'manifest.json',base/'research/nemar/kinematics'/ds/'manifest.json')
    if hashlib.sha256(raw).hexdigest()!=row.manifest_sha256:raise ValueError('Release changed')
    rows=[]
    for item in json.loads(raw):
        k=part(study,item['path'])
        if k:rows.append(object_row(item,pre,study+'-'+k,ref,row.license))
    assert rows and len(rows)==len(set(r['file']for r in rows))
    t=pd.DataFrame(rows)
    if study=='Prehension':
        assert sum(t.file.str.endswith('_eeg.eeg'))==28 and sum(t.file.str.endswith('_events.tsv'))==14
        assert not t[t.file.str.endswith('.eeg')].identity.duplicated().any()
    if study=='CMT':
        assert sum(t.file.str.endswith('_beh.tsv'))==sum(t.file.str.endswith('_samples.csv'))==306
        assert sum(t.file.str.endswith('_eeg.edf'))==40
    if study=='Kinematic':assert sum(t.file.str.endswith('.set'))==sum(t.file.str.endswith('.fdt'))==20
    if study=='Moving':assert sum(t.file.str.endswith('.edf'))==11
    dst=ROOT/'catalog'/('source_'+study+'_motion.csv')
    if dst.exists():pd.testing.assert_frame_equal(pd.read_csv(dst),t)
    else:save(dst,rows)
    return rows
def acquire(base,folder,study,groups,n=6):
    rows=plan(base,study)
    if groups=='plan':
        print(study,len(rows),sum(r['bytes'] for r in rows));return
    names=[study+'-'+k for k in groups.split(',')]
    cand=[r for r in rows if r['dataset']in names]
    if set(r['dataset']for r in cand)!=set(names):raise ValueError(groups)
    with ThreadPoolExecutor(n)as pool:assets=list(pool.map(retrieve,[(folder,t)for t in cand]))
    if 'Meta' in groups.split(','):
        ds,doi=SOURCES[study]
        meta=json.loads((folder/(study+'-Meta')/'dataset_description.json').read_bytes())
        z=pd.read_csv(ROOT/'catalog/kinematic_candidates.csv').set_index('dataset').loc[ds]
        assert meta['License']==z.license and meta['DatasetDOI']==z.doi and 'v'+meta['Version']==z.version
        assert doi.lower() in json.dumps(meta).lower()
        records=[dict(file=a['file'],sha256=a['sha256'],bytes=a['bytes'])for a in assets if a['dataset']==study+'-Meta']
        path=ROOT/'catalog'/(study+'_motion_meta.csv')
        if path.exists():pd.testing.assert_frame_equal(pd.read_csv(path),pd.DataFrame(records))
        else:save(path,records)
    print(study,groups,len(assets),sum(x['bytes']for x in assets))
if __name__=='__main__':acquire(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],*map(int,sys.argv[5:]))
