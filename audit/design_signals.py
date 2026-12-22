"""Acquire only physiological files, program and needed technical sidecars from S187 pins."""
import sys,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from event_designs import ROOT,HOST,DESIGNS,object_row
from external_sources import retrieve,save

def keep(study,name):
    if study=='SitStand' and name=='code/dataset_bids_export.m':return True
    if study=='NeuRow':
        return name.startswith('sourcedata/sub-') and '/task/' in name and name.endswith(('.eeg','.vhdr'))
    if not name.startswith('sub-'):return False
    if study=='Proteus' and 'task-Baseline' in name:return False
    return name.endswith(('_eeg.set','_eeg.edf','_eeg.bdf','_channels.tsv','_eeg.json'))

def pinned(base,study):
    ds,rev,doi,license=DESIGNS[study]
    pin=pd.read_csv(ROOT/'catalog/design_versions.csv').set_index('study').loc[study]
    raw=(base/'Manifests'/(ds+'.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==pin.sha256 and pin.dataset==ds and pin.reference==doi and pin.version==rev and pin.license==license
    rows=[object_row(i,HOST+ds+'/'+rev+'/',study,doi,license) for i in json.loads(raw) if keep(study,i['path'])]
    if not rows or len(rows)!=len({i['file'] for i in rows}):raise ValueError
    return rows

def acquire(base,study,out,n=5,group='all'):
    rows=pinned(base,study)
    if group=='info':rows=[r for r in rows if not r['file'].endswith(('.set','.bdf','.edf','.eeg'))]
    elif group!='all':
        ids=group.split(',')
        rows=[r for r in rows if any(('sub-'+id+'/') in r['file'] for id in ids)]
    with ThreadPoolExecutor(n) as pool:done=list(pool.map(retrieve,[(out,r) for r in rows]))
    t=pd.DataFrame(done)
    if group=='all':
        path=ROOT/'catalog'/('source_'+study+'_signals.csv')
        if path.exists():pd.testing.assert_frame_equal(pd.read_csv(path),t)
        else:save(path,done)
        assert t.loc[t.bytes>100000,'sha256'].is_unique
    print(study,group,'objects',len(done),'bytes',int(t.bytes.sum()))
if __name__=='__main__':acquire(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]),*sys.argv[5:])
