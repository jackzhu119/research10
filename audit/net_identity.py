"""S159a. Scope repeated files using release hashes and original derivation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,sys
import numpy as np
import pandas as pd
from external_sources import ROOT
from nemar_screen import fetch
PIN='0e3de24ea057e15ead51f7baeb3d5058d632a4e8'
URL='https://raw.githubusercontent.com/nemarDatasets/nm000305/'+PIN+'/'
EXPOSED={1,6,7,15,17}
def check(base,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    t=pd.read_csv(ROOT/'catalog/source_NET.csv')
    t=t[t.file.str.endswith('.eeg')].copy()
    assert len(t)==456 and t.identity.nunique()==408
    ref=json.loads((base/'NET-Meta/sourcedata/sourcedata_provenance.json').read_text())
    upstream={'sourcedata/'+x['file']:x for x in ref['files']}
    assert ref['retrieved']=='2026-10-05'
    def verify(row):
        key=row.file;h=row.identity.split(':')[1];source=upstream[key]
        assert source['bytes']==row.bytes and source['sha256']==h
        if row.repeated:
            expected=f'/annex/objects/SHA256E-s{row.bytes}--{h}.eeg'
            raw=fetch(URL+key,folder/'annex'/key.replace('/','_'))
            assert raw.decode().strip()==expected
        a,b,e=key.split('/')[1:3]+[key.split('_run-')[1][:2]]
        p,d,r=int(a[-2:]),int(b[-2:]),int(e)
        assert int(source['subject'])==p
        f=base/'NETInputs'/f'NET-{p:02}-{d}-{r}.npz'
        with np.load(f) as z:
            return pd.DataFrame(dict(person=p,day=d,run=r,trial=np.arange(len(z['y'])),
             label=z['y'],sample=z['cue'],digest=z['digest'],recording=h))
    t['repeated']=t.identity.duplicated(False)
    with ThreadPoolExecutor(4) as pool:windows=pd.concat(pool.map(verify,t.itertuples()),ignore_index=True)
    w=windows;g=w.groupby('digest')
    assert len(w)==14431 and w.digest.nunique()==12988
    assert g.recording.nunique().max()==g.label.nunique().max()==g['sample'].nunique().max()==g.trial.nunique().max()==1
    repeated=w[w.digest.duplicated(False)];assert len(repeated)==2352
    assert set(repeated.person)==EXPOSED
    ids={k:set([k]) for k in range(1,20)}
    for _,v in repeated.groupby('recording'):
        group=set(v.person)
        for k in group:ids[k]|=group
    while any(ids[i]!=ids[j] for i in ids for j in ids[i]):
        ids={i:set.union(*(ids[j] for j in ids[i])) for i in ids}
    w['cluster']=w.person.map({p:min(m) for p,m in ids.items()})
    full_train=set(w[w.day==1].digest)
    train=set(zip(w[w.day==1].person,w[w.day==1].digest))
    w['overlap']=(w.day!=1)&w.digest.isin(full_train)
    w['self_copy']=(w.day!=1)&np.array([q in train for q in zip(w.person,w.digest)])
    assert set(w[w.self_copy].person)=={7} and w.cluster.nunique()==16
    main=w[~w.person.isin(EXPOSED)]
    assert main.digest.is_unique and main.recording.nunique()==14*24
    w.to_csv(folder/'crosswalk.csv',index=False)
    out=[]
    for name,u in [('all_as_released',w),('primary_disjoint',main),
                  ('components_exclude_self_copy',w[w.person!=7])]:
        a=u[u.day==1];b=u[u.day!=1]
        out.append(dict(analysis=name,identifiers=u.person.nunique(),clusters=u.cluster.nunique(),
              files=len(u.groupby(['person','day','run'])),unique_files=u.recording.nunique(),
              events=len(u),unique_events=u.digest.nunique(),repeated_rows=u.digest.duplicated(False).sum(),
              training=len(a),held=len(b),held_unique=b.digest.nunique(),within_train_leak=u.self_copy.sum(),
              any_train_leak=u.overlap.sum(),conflicting_labels=sum(u.groupby('digest').label.nunique()>1)))
    report=pd.DataFrame(out);report.to_csv(dest/'NET_independence.csv',index=False)
    t.groupby(t.groupby('identity').identity.transform('size').rename('copies')).agg(paths=('identity','size'),
             distinct=('identity','nunique'),annex_verified=('repeated','sum')).to_csv(dest/'NET_annex.csv')
    print(report.to_string(index=False))
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
