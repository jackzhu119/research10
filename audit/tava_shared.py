"""S164. Compare source signals in same-clock and ordinary pairs after restoration."""
from pathlib import Path
import sys,itertools,hashlib,io,zipfile
import numpy as np
import pandas as pd
from scipy.signal import correlate
from extra_signal import parse_tava,verify_blob,sha,ROOT,json

def data(base,p):
    root=base/'new/Tava-Meta'
    pins={r['file']:r for r in json.loads((root/'sourcedata/sourcedata_provenance.json').read_bytes())['files']}
    folder=base/'restore'/('TavaRaw-01' if p<=3 else 'TavaRaw-03')
    code=f'P{p:02}'
    archive,=(folder/f'Tava-{p:02}').rglob(code+'.zip')
    assert sha(archive)==pins['zenodo/18967205/'+code+'.zip']['sha256']
    with zipfile.ZipFile(archive) as z:
        name=code+'_Se04.zip';blob=z.read(name)
        verify_blob(blob,pins[code+'/'+name])
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        dat,=z.namelist();b=z.read(dat)
    verify_blob(b,pins[code+'/'+dat])
    x,t,y,width,opening=parse_tava(b)
    with np.load(base/'new/TavaInputs'/f'Tava-{p:02}-4.npz') as d:
        np.testing.assert_array_equal(d['cue'],t);np.testing.assert_array_equal(d['y'],y)
    # 3-s active intervals. First differences reduce drift. Also check raw identity.
    x=x[:,t[:,None]+np.arange(3000)]
    return x,t,y

def run(base,dest):
    table=[]
    d={k:data(base,k) for k in (1,2,3,7,8,9)}
    for a,b in itertools.combinations(d,2):
        x,u,y=d[a];z,t,h=d[b]
        v,w=np.diff(x,axis=-1),np.diff(z,axis=-1)
        # Normalized products separately for each channel x epoch pair.
        c=(v*w).sum(-1)/np.sqrt((v*v).sum(-1)*(w*w).sum(-1))
        known=np.array_equal(u,t) and np.array_equal(y,h)
        table.append(dict(same_schedule=known,n=len(y),onsets_matched=np.sum(u==t),labels_matched=np.sum(y==h),
                        raw_equality=(x==z).mean(),identical_epochs=(x==z).all(axis=(0,2)).sum(),
                        matched_traces=(x==z).all(axis=-1).sum(),median_abs_r=np.nanmedian(abs(c)),upper_abs_r=np.nanmax(abs(c)),
                        flat_traces=(~np.isfinite(c)).sum()))
    t=pd.DataFrame(table)
    assert t.same_schedule.sum()==1
    z=t.groupby('same_schedule').agg(pairs=('n','size'),same_cues=('onsets_matched','mean'),
      same_labels=('labels_matched','mean'),same_samples=('raw_equality','mean'),same_trials=('identical_epochs','sum'),
      same_channel_trials=('matched_traces','sum'),median_abs_r=('median_abs_r','median'),
      upper_abs_r=('upper_abs_r','max'),flat=('flat_traces','sum'))
    print(z.to_string());z.to_csv(dest/'Tava_clock_pair.csv')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
