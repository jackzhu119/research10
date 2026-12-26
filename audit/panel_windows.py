"""BNCI S293. Record all 8 common channels, no targets in the derived signals."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from panel_native import runs,segment,sha,ROOT
from oddball_windows import bins
SITES='Fz Cz P3 Pz P4 PO7 Oz PO8'.split()
def extract(base):
    d=base/'s293features'
    d.mkdir(exist_ok=True)
    counts=[]
    for r in runs(base):
        t,ids=segment(r.codes,r.trial,r.rep)
        assert r.X.shape==(len(r.codes),len(r.channels))
        assert len(set(r.channels))==len(r.channels)
        ix=[r.channels.index(q)for q in SITES]
        x=r.X[:,ix]
        out={}
        for view in ['post','pre']:
            y,a=bins(x,t.ravel(),r.fs,view=='post')
            assert a.all() and np.isfinite(y).all()
            out[view]=y.reshape(*t.shape,7,len(ix))
        u=dict(**out,channels=np.array(SITES),ticks=t,physical=ids,cycles=r.rep,rate=r.fs)
        f=d/f'{r.tag}-{r.person:02}-{r.run:02}.npz'
        np.savez_compressed(f,**u)
        with np.load(f,allow_pickle=False)as stored:
            for name,z in u.items():np.testing.assert_array_equal(stored[name],z)
        counts.append(dict(tag=r.tag,person=r.person,run=r.run,sha256=sha(f),channels=len(ix),fs=r.fs,
            trials=len(t),events=t.size,peak=np.max(np.abs(out['post'])),data_rows=len(x),
            selected_indices=' '.join(map(str,ix))))
    u=pd.DataFrame(counts);u.to_csv(d/'receipt.csv',index=False)
    assert u.sha256.nunique()==len(u)==88 and u.trials.sum()==740
    v=u.groupby('tag').agg(runs=('run','size'),distinct=('sha256','nunique'),trials=('trials','sum'),
        events=('events','sum'),peak=('peak','max'),rows=('data_rows','sum'),sites=('channels','min'),rate=('fs','min'))
    v.to_csv(ROOT/'results/S293/windows.csv');print(v.to_string())
if __name__=='__main__':extract(Path(sys.argv[1]))
