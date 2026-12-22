"""Technical feasibility of looking beyond the cues at the same electrodes, blinded to signals."""
from pathlib import Path
from collections import Counter
import os,json,re,pandas as pd,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from nemar_screen import HOST,fetch,ROOT
from event_designs import object_row
from external_sources import retrieve
CANDIDATES='nm000145 nm000146 nm000177 nm000237 nm000245 nm000250 nm000291 nm000300 nm000306 nm000318 nm000327 nm000338 nm000348 nm000369 nm001695 on006840 nm001208 nm001372'.split()
def examine(root,a):
    ds=a['dataset_id'];ver=a['latest_version'];pre=HOST+ds+'/'+ver+'/'
    data=fetch(pre+'manifest.json',root/ds/'manifest.json')
    manifest=json.loads(data)
    sig=[z for z in manifest if z['path'].startswith('sub-') and z['path'].endswith(('.set','.edf','.bdf','.fdt','.eeg','.snirf','.vhdr','.fif','.gdf','.mat'))]
    ev=[z for z in manifest if z['path'].startswith('sub-') and z['path'].endswith('events.tsv')]
    rows=[q for q in manifest if q['path'] in ['README','README.md','CHANGES','dataset_description.json']]
    sample={}
    for q in manifest:
        name=q['path']
        if name.startswith('sub-') and name.endswith(('events.tsv','_channels.tsv','_eeg.json','_ieeg.json','_events.json')) and q['size']<500000:
            b=re.search('task-([a-zA-Z0-9]+)',name)
            key=(name.split('_')[-1],b[1] if b else '')
            if key not in sample:sample[key]=q
    for q in rows+list(sample.values()):
        retrieve((root,object_row(q,pre,ds,a['concept_doi'],a['license'])))
    meta=json.loads((root/ds/'dataset_description.json').read_text())
    source=str(meta.get('SourceDatasets',''))[:180]
    f=[q for (k,t),q in sample.items() if k=='channels.tsv']
    if f:
        c=pd.read_csv(root/ds/f[0]['path'],sep='\t')
        xx=set(str(n).upper().replace('EEG ','').strip(' .')for n in c.name)
        need=set('C3 C4 FC3 FC4 C1 C2 C5 C6 CP3 CP4'.split())
        missing=' '.join(sorted(need-xx)) or 'none'
    else:missing='unknown'
    return dict(dataset=ds,version=ver,n=a['subject_count'],doi=a['concept_doi'],license=a['license'],source=source,
        manifest_sha256=hashlib.sha256(data).hexdigest(),n_event_files=len(ev),n_signal_files=len(sig),signal_bytes=sum(q['size'] for q in sig),
        first_missing=missing,metadata=len(rows)+len(sample),tasks=str(a['tasks'])[:130])
def run(p):
    index=json.loads((p/'motor.json').read_text())
    inputs={a['dataset_id']:a for a in index}
    def work(ds):
        try:return examine(p/'phase',inputs[ds])
        except Exception as e:print(ds,repr(e)[:150]);return None
    with ThreadPoolExecutor(5) as pool:out=list(pool.map(work,CANDIDATES))
    t=pd.DataFrame([q for q in out if q])
    print(t[['dataset','n','n_event_files','signal_bytes','first_missing','tasks']].to_string(index=False,max_colwidth=34))
    if len(t)==len(CANDIDATES):t.to_csv(ROOT/'catalog/phase_candidates.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]))
