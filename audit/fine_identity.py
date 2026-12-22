"""S188. Compare EDF signal bytes across original runs and NEMAR after header anonymization."""
from pathlib import Path
from itertools import combinations
import zipfile,re,hashlib,io,sys,json
import numpy as np
import pandas as pd
from nemar_screen import ROOT,fetch,HOST
from multisite_source import sha

def key(name):
    p,r,mode=re.fullmatch(r'edffile/sub-(\d{2})/Sub\1-(\d{2})-para(\d)-AOBCI-eeg.edf',name).groups()
    return int(p),int(r),int(mode)

def signal(data):
    assert int(data[252:256])==32 and int(data[184:192])==8448
    duration=int(data[236:244])
    assert float(data[244:252])==1 and len(data)==8448+duration*32000
    def items(field,size):
        a=256+32*field
        return [data[a+i*size:a+(i+1)*size].decode('latin-1').strip() for i in range(32)]
    assert all(int(v)==500 for v in items(216,8))
    chans=items(0,16)
    assert len(set(chans))==32
    valid=0
    for lo,hi in zip(items(104,8),items(112,8)):
        try:valid+=int(np.isfinite(float(lo)) and np.isfinite(float(hi)) and float(lo)<float(hi))
        except ValueError:pass
    return duration,chans,valid

def fixed(u):
    # Verified on independent downloads. Change no byte after the recording fields.
    a=bytearray(u);a[12:23]=a[98:109]=b' '*11;a[168:184]=b'01.01.8501.01.85'
    return a

def audit(base,log,dest):
    for p in (log,dest):p.mkdir(parents=True,exist_ok=True)
    f=base/'Fine-edffile/edffile.zip'
    a=pd.read_csv(ROOT/'catalog/source_Fine_edffile.csv').iloc[0]
    assert sha(f)==a.sha256
    prefix=HOST+'nm001650/v1.0.0/'
    blob=fetch(prefix+'manifest.json',base/'new/nm001650/manifest.json')
    assert hashlib.sha256(blob).hexdigest()=='bd9b6abe0195bce95aa87b825727c015cc6dcab8e81185c8151a5cfb2bab25a4'
    m={t['path']:t for t in json.loads(blob) if t['path'].endswith('.edf')}
    assert len(m)==239
    records=[];events={}
    ref=None
    with zipfile.ZipFile(f) as z,zipfile.ZipFile(base/'designs/Yang/soucedata_events.zip') as ev:
        for s in sorted(j for j in z.namelist() if j.endswith('.edf')):
            p,r,c=key(s)
            u=z.read(s)
            length,channels,valid=signal(u)
            if ref is None:ref=channels
            assert ref==channels
            row=f'sub-{p:02}/eeg/sub-{p:02}_task-motorimagery_run-{r:02}_eeg.edf'
            name=f'soucedata_events/sub-{p:02}/Sub{p:02}-{r:02}-AOBCI-eeg-stimevent.tsv'
            t=pd.read_csv(io.BytesIO(ev.read(name)),sep='\t');assert len(t)==60
            y=t[t.stim_file=='stim2']
            events[p,r]=(y.action.to_numpy(),y.onset.to_numpy())
            changed=hashlib.sha256(fixed(u)).hexdigest()
            ok=row in m and changed==m[row]['checksum']
            witness=(p,r) in [(1,1),(9,8),(10,1)] or (not ok and row in m)
            exact=False
            if witness:
                data=fetch(prefix+row,base/'Fine-verify'/row)
                assert hashlib.sha256(data).hexdigest()==m[row]['checksum']
                exact=(data[8448:]==u[8448:])
            records.append(dict(person=p,run=r,mode=c,original=s,bytes=len(u),seconds=length,
                valid_range=valid,hash=hashlib.sha256(u).hexdigest(),payload=hashlib.sha256(u[8448:]).hexdigest(),
                mirrored=row in m,masked_id=ok,witness=witness,verified_payload=exact,
                end_late=y.onset.max()+3000>length*1000,missed_cues=(y.onset+3000>length*1000).sum()))
    v=pd.DataFrame(records)
    assert len(v)==240 and not v.duplicated(['person','run']).any()
    v.to_csv(log/'edf.csv',index=False)
    matches=[];collisions=v[v.duplicated('payload',keep=False)]
    for h,g in collisions.groupby('payload'):
        for a,b in combinations(g.itertuples(),2):
            x,t=events[a.person,a.run];y,s=events[b.person,b.run]
            matches.append(dict(between=a.person!=b.person,whole=a.hash==b.hash,
               different=int((x!=y).sum()),actions=len(x),timing=int((t!=s).sum())))
    pairs=pd.DataFrame(matches)
    pairs.groupby('between').agg(pairs=('whole','size'),identical_members=('whole','sum'),
        disagreeing_slots=('different','sum'),total=('actions','sum'),timing_differences=('timing','sum')).to_csv(dest/'conflicts.csv')
    report=dict(files=len(v),unique_files=v.hash.nunique(),unique_payloads=v.payload.nunique(),
        repeated=len(collisions),people=collisions.person.nunique(),group_count=collisions.payload.nunique(),
        mirror_count=v.mirrored.sum(),reproduced_hash=v.masked_id.sum(),downloaded=v.witness.sum(),
        matching=v.verified_payload.sum(),all_ranges=(v.valid_range==32).sum(),no_ranges=(v.valid_range==0).sum(),
        late_runs=v.end_late.sum(),late_cues=v.missed_cues.sum())
    print(report);print(pd.read_csv(dest/'conflicts.csv').to_string(index=False))
    pd.DataFrame([report]).to_csv(dest/'coverage.csv',index=False)
if __name__=='__main__':audit(*map(Path,sys.argv[1:4]))
