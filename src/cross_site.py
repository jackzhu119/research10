"""Read the Drive training set with person-level partitions and a frozen run exclusion."""
from pathlib import Path
import numpy as np
import pandas as pd
from multisite_source import CORE,sha

def subject(path,row):
    f=path/row.file
    if f.name!=f'{row.dataset}-{row.person:03}.npz' or sha(f)!=row.sha256 or f.stat().st_size!=row.bytes:
        raise ValueError('Training input fingerprint mismatch')
    with np.load(f,allow_pickle=False) as z:
        assert int(z['person'])==row.person and str(z['dataset'])==row.dataset
        assert int(z['rate'])==200 and z['channels'].tolist()==CORE
        assert len(z['y'])==row.rows and z['valid'].sum()==row.valid
        ok=z['valid'].copy()
        if row.dataset=='Dreyer' and row.person==13:
            assert np.count_nonzero(z['run']==6)==40
            ok&=z['run']!=6
        return {k:z[k][ok] for k in ('wave','y','index','run','visit','event','phase','flag')}

def all_subjects(base,only=None):
    rows=pd.read_csv(base/'receipts.csv')
    if rows.duplicated(['dataset','person']).any():raise ValueError('Duplicate person')
    for r in rows.itertuples(index=False):
        if only is not None and r.dataset not in only:continue
        yield r.dataset,r.person,subject(base,r)
