"""S584. Cross-check a separate public speller key before quantifying accuracy."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE, ROOT, tab
from matrix_views import OB, SCRIPT, name
from openbmi_native import NATIVE
from typing_packets import digest

SOURCE=BASE/'s584official'
ITEMS='ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789 '
FICHIER='random_cell_order.mat'
JOBS=[(p,v)for p in range(1,55)for v in (1,2)]


def codebook(folder=SOURCE):
    row,=[m for m in json.loads((ROOT/'catalog/openbmi_analysis.json').read_text())if m['path'].endswith(FICHIER)]
    path=folder/FICHIER
    if sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Official matrix digest')
    blocks=loadmat(path,simplify_cells=True)['rc_order']
    assert len(blocks)==10
    x=np.asarray(list(blocks[:5]))
    assert x.shape==(5,12,6)and np.array_equal(x.astype(int),x)
    a=(x[...,None]==np.arange(1,37)).any(2).astype(int)
    assert (a.sum(1)==2).all()and(a.sum(2)==6).all()
    a=a.reshape(60,36)
    assert len(np.unique(a.T,axis=0))==36
    return a


def instruction(phase):
    return np.array([ITEMS.index(s)for s in SCRIPT[phase]],int)


def verify():
    m=pd.read_csv(ROOT/'results/S566/seal.csv').set_index('tag')
    path=NATIVE/'mapping'
    assert digest(list(path.glob('*.npz')))==m.loc['mapping'].to_dict()
    code=codebook()
    results=[]
    for p,v in JOBS:
        for phase in ('train','test'):
            cue=instruction(phase)
            y=code[:,cue].T
            with np.load(path/name(OB,p,v,phase))as a:
                ix=a['source']
                truth=a['source_order'].astype(int).reshape(-1,60)
            chrono=truth.ravel()[ix].reshape(-1,60)
            decode=truth@code
            ok=decode.max(axis=1)==10
            native=decode.argmax(axis=1)
            assert np.array_equal((native==cue)&ok,(truth==y).all(1))
            row=dict(p=p,v=v,phase=phase,split='held'if p>2 else 'pilot',records=1,
                     commands=len(cue),events=int(y.size),role_conflict=(truth!=y).sum(),
                     raw_mask_match=(truth==y).all(1).sum(),clock_mask_match=(chrono==y).all(1).sum(),
                     recovered=ok.sum(),correct=((native==cue)&ok).sum(),unmatched=(~ok).sum(),
                     completely_correct=int((y==truth).all()),
                     chronological_conflict=(chrono!=y).sum(),
                     before_sort=sha256(truth.astype('u1').tobytes()).hexdigest(),
                     after_sort=sha256(chrono.astype('u1').tobytes()).hexdigest())
            results.append(row)
    d=pd.DataFrame(results)
    out=BASE/'s584log';out.mkdir(exist_ok=True)
    d.to_csv(out/'crosswalk.csv',index=False)
    s=d.drop(columns=['p','v']).groupby(['phase','split'])
    t=s.sum(numeric_only=True).join(s[['before_sort','after_sort']].nunique()).reset_index()
    tab(584,'physical',t)
    tab(584,'codebook',[dict(sequences=j,options=36,exposures=2*j,
          distinct=len(np.unique(code[:12*j].T,axis=0)),max_common=np.max(code[:12*j].T@code[:12*j]-2*j*np.eye(36)))
          for j in range(1,6)])
    print(t.to_string(index=False))


if __name__=='__main__':verify()
