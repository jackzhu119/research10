"""Pin selected raw files and sidecars against the S220 technical screen."""
import re,json,hashlib,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from event_designs import ROOT,HOST,object_row
from external_sources import retrieve,save
from nemar_screen import fetch
SOURCES={'IACKD':('on006840','10.18112/openneuro.ds006840.v1.0.0')}
def part(study,path):
    if path in ('README','README.md','CHANGES','dataset_description.json','task-ihc_events.json',
          'sourcedata/README.md','sourcedata/sourcedata_provenance.json'):return 'Meta'
    if study=='IACKD':
        if '/sourcedata/beh/' in path and path.endswith(('.tsv','.json')):return 'Behavior'
        if path.startswith('derivatives/movement-execution/'):
            if path.endswith('.mat'):return 'Motion'
            if path.endswith(('dataset_description.json','fields.json')):return 'Meta'
        if path.startswith('sub-') and '/eeg/' in path:
            if path.endswith('_eeg.eeg'):return path.split('/')[0][4:]
            if path.endswith(('_eeg.vmrk','_eeg.vhdr','_eeg.json','_channels.tsv','_events.tsv')):return 'Meta'
def plan(root,study):
    ds,doi=SOURCES[study]
    row=pd.read_csv(ROOT/'catalog/phase_candidates.csv').set_index('dataset').loc[ds]
    pre=HOST+ds+'/'+row.version+'/'
    raw=fetch(pre+'manifest.json',root/'research/nemar/phase'/ds/'manifest.json')
    if hashlib.sha256(raw).hexdigest()!=row.manifest_sha256:raise ValueError('Release changed')
    rows=[]
    for item in json.loads(raw):
        k=part(study,item['path'])
        if k:rows.append(object_row(item,pre,study+'-'+k,doi,row.license))
    assert rows and len({x['file'] for x in rows})==len(rows)
    t=pd.DataFrame(rows)
    if study=='IACKD':
        assert sum(t.file.str.endswith('.eeg'))==sum(t.file.str.endswith('.mat'))==128
        assert not t[t.file.str.endswith(('.eeg','.mat'))].identity.duplicated().any()
    dst=ROOT/'catalog'/('source_'+study+'_phase.csv')
    if study=='IACKD':
        b=t[t.dataset=='IACKD-Behavior']
        assert len(b)==512
        plus=ROOT/'catalog/source_IACKD_behavior.csv'
        if plus.exists():pd.testing.assert_frame_equal(b.reset_index(drop=True),pd.read_csv(plus))
        else:save(plus,b.to_dict('records'))
        t=t[t.dataset!='IACKD-Behavior'].reset_index(drop=True)
    if dst.exists():pd.testing.assert_frame_equal(t,pd.read_csv(dst))
    else:save(dst,t.to_dict('records'))
    return rows

def acquire(root,folder,study,groups,n=6):
    rows=plan(root,study);names=[study+'-'+k for k in groups.split(',')]
    selected=[x for x in rows if x['dataset'] in names]
    if set(names)!={x['dataset'] for x in selected}:raise ValueError(groups)
    with ThreadPoolExecutor(n) as pool:out=list(pool.map(retrieve,[(folder,x) for x in selected]))
    if 'Meta' in groups.split(','):
        ds,doi=SOURCES[study]
        f=folder/(study+'-Meta')/'dataset_description.json';meta=json.loads(f.read_text())
        z=pd.read_csv(ROOT/'catalog/phase_candidates.csv').set_index('dataset').loc[ds]
        assert meta['License']==z.license and meta['DatasetDOI']==z.doi and 'v'+meta['Version']==z.version
        assert doi in json.dumps(meta)
        t=[dict(file=x['file'],sha256=x['sha256'],bytes=x['bytes'])for x in out if x['dataset']==study+'-Meta']
        dst=ROOT/'catalog'/(study+'_phase_meta.csv')
        if dst.exists():pd.testing.assert_frame_equal(pd.read_csv(dst),pd.DataFrame(t))
        else:save(dst,t)
    print(study,groups,len(out),sum(x['bytes'] for x in out))
if __name__=='__main__':acquire(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],*map(int,sys.argv[5:]))
