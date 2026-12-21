"""S128. Verify and reduce the 654 public recordings without importing private code."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,io,json,sys,zipfile
import pandas as pd
import numpy as np
from physionet_source import index,digest
from physio_clock import edf,independent,wfdb,compare
from fixed_drive import features

R5='6547959c5000b76f005f7ebd2b49c2ff37d3d9dbc612714cdc7b9f12fa75b228'
def inspect(job):
    f,h,side_hash,cache=job
    p=int(f.stem[1:4]);run=int(f.stem[5:7])
    task='MI' if run in (4,8,12) else 'ME'
    assert digest(f.read_bytes())==h
    note=f.with_suffix('.edf.event').read_bytes()
    assert digest(note)==side_hash
    x,names,c,qc=edf(f)
    independent(f,x,names,c)
    d=wfdb(note)
    match=compare(c,d)
    chosen,amp,pre,support=features(x,names,c)
    keys=dict(person=p,run=run,task=task)
    stats=dict(**keys,**qc,**match,**support)
    checks=[]
    for code in [0,1,2]:
        a=c.code==code
        b=d.code==code
        side=set(zip(d.start[b],d.n[b],strict=True))
        native=set(zip(c.start[a],c.n[a],strict=True))
        checks.append(dict(**keys,code=code,fs=c.fs,edf=a.sum(),present=len(native&side),
                      absent=len(native-side),unexplained=len(side-native)))
    fields=dict(amp=amp,pre=pre,code=c.code,onset=c.onset,duration=c.duration,
        start=c.start,fs=c.fs,selected=chosen,chain=c.chained,record=c.record,
        side_start=d.start,side_duration=d.duration,side_code=d.code)
    g=cache/(f.stem+'.npz')
    np.savez_compressed(g,**fields)
    ledger=dict(source=f.name,original=h,sidecar=side_hash,features=digest(g.read_bytes()),
          n=len(chosen),fs=c.fs,events=len(c.code))
    return stats,checks,ledger

def historical(t,cache,r5):
    if digest(r5.read_bytes())!=R5:raise ValueError('Unexpected prepared inputs')
    out=[]
    with zipfile.ZipFile(r5) as z:
        for p in range(1,110):
            with np.load(io.BytesIO(z.read(f'S{p:03}.npz')),allow_pickle=False) as a:
                h=dict(zip(a['raw_source_run'],a['raw_source_sha256'],strict=True))
                for run in (4,8,12):
                    g=f'S{p:03}R{run:02}'
                    assert h[run]==t.loc[g+'.edf','original']
                    v=a['run']==run
                    with np.load(cache/(g+'.npz'),allow_pickle=False) as b:
                        assert np.array_equal(a['source_sample_rate'][v],np.full(v.sum(),b['fs']))
                        assert np.array_equal(a['hand'][v],b['code']-1)
                        assert np.array_equal(a['annotation'][v],['T'+str(k) for k in b['code']])
                        assert np.array_equal(a['onset_sample'][v],b['start'])
                        np.testing.assert_allclose(a['onset_s'][v],b['onset'],atol=1e-9,rtol=0)
                        np.testing.assert_allclose(a['duration_s'][v],b['duration'],atol=1e-9,rtol=0)
                        out.append(dict(files=1,events=v.sum(),active=(b['code']>0).sum(),retained=len(b['selected'])))
    return pd.DataFrame(out).sum().to_frame().T

def run(base,cache,dest,jobs,r5=None):
    src={k:h for _,k,h in index(base)}
    tasks=[(base/Path(k).name,h,src[k+'.event'],cache) for k,h in src.items() if k.endswith('.edf')]
    assert len(tasks)==654
    cache.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool:
        states,checks,hashes=zip(*pool.map(inspect,tasks),strict=True)
    data=pd.DataFrame(states)
    data.to_csv(cache/'qc.csv',index=False)
    t=pd.DataFrame(hashes).set_index('source')
    t.to_csv(cache/'features.csv')
    if r5 is not None:
        h=historical(t,cache,r5);print(h.to_string(index=False))
        h.to_csv(dest/'linkage.csv',index=False)
    z=pd.DataFrame([q for block in checks for q in block])
    ordered=z.groupby(['task','fs','code'])
    audit=ordered[['edf','present','absent','unexplained']].sum()
    audit['files_with_omissions']=ordered.absent.apply(lambda a:(a>0).sum())
    audit.to_csv(dest/'events.csv')
    print(audit.to_string())
    by=['task','fs']
    g=data.groupby(by)
    agg=dict(files=('run','size'),people=('person','nunique'),earliest=('min_uV','min'),latest=('max_uV','max'),
      max_drift=('max_drift','max'),sidecar_affected=('missing_printed',lambda x:(x>0).sum()))
    out=g.agg(**agg).rename(columns={'earliest':'minimum_uV','latest':'maximum_uV'})
    for k in ['flat_channels','at_rail','outside','seconds','values','events','sidecar',
      'matched_printed','missing_printed','extra_printed','matched_chain','missing_chain','extra_chain',
      'outside_both','nominal_drift','block_printed','block_chain','integer_duration_fail',
      'active','short','unsupported','nonfinite','valid','left','right','missing_pre']:
        out[k]=g[k].sum()
    out.to_csv(dest/'coverage.csv')
    data.groupby(['task','fs','filters']).size().rename('files').to_csv(dest/'headers.csv')
    print(out.T.to_string())
    per=data.groupby(['task','person']).valid.sum()
    print('minimum valid per person',per.groupby(level=0).min().to_dict())
    d=per.groupby(level=0).agg(['min','median','max','size','sum'])
    d.to_csv(dest/'coverage_person.csv')
    info=dict(fingerprint=digest((cache/'features.csv').read_bytes()),files=len(t),records=int(t.events.sum()),
             retained=int(t.n.sum()),note='SHA-256 of the ordered feature ledger. Full QC, features and ledger reside in private storage.')
    (dest/'fingerprint.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),int(sys.argv[4]),Path(sys.argv[5]) if len(sys.argv)>5 else None)
