"""Synchronized data in a common partially observed grid for center-out control."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from public_files import ROOT
from wide_data import stg_blocks,LABELS
from wang_full import file,source
from stieger_eeg import digest

@dataclass
class Movement:
    dataset:str
    person:int
    visit:int
    block:int
    run:np.ndarray
    n:np.ndarray
    command:np.ndarray
    actual:np.ndarray
    steps:list
    points:list
    def __post_init__(self):
        n=len(self.run)
        assert all(len(z)==n for z in [self.n,self.command,self.actual,self.steps,self.points])
        assert np.array_equal(np.maximum(self.n-3,0),[len(x) for x in self.steps])
        assert np.array_equal(self.n,[len(x) for x in self.points])
        assert self.n.max()<=151 and set(self.command[self.run==1])=={1,2,3,4}
        assert np.all(self.run==np.sort(self.run))

def stg(base,people):
    for b in stg_blocks(base,people):
        with np.load(base/f'knots/V{b.visit:02d}/S{b.person:02d}.npz') as q:
            k=q['keys']
            sl=np.split(np.flatnonzero(k[:,1]==3),2)[b.block-1]
            np.testing.assert_array_equal(k[sl,4],b.command)
            np.testing.assert_array_equal(k[sl,6],40*b.n)
            p=(q['points'][sl]-.5)*4095
        yield Movement('Stieger',b.person,b.visit,b.block,b.run,b.n,b.command,b.actual,
                    [x[3:] for x in b.steps],[z[:n] for z,n in zip(p,b.n,strict=True)])

def wang(base,people):
    t=source()
    for (p,v),a in t[t.person.isin(people)].groupby(['person','visit']):
        a=a.sort_values('run')
        assert list(a.run)==list(range(1,7))
        for j in range(2):
            full=[];paths=[];signals=[]
            for run,row in enumerate(a.iloc[j*3:(j+1)*3].itertuples(),1):
                src=file(base,row.source)
                orig=base/'wang'/src.name
                for f in [src,orig]:
                    info=json.loads(f.with_suffix('.json').read_text())
                    assert info['derived']==digest(f) and info['sha256']==row.sha256
                with np.load(src) as data,np.load(orig) as prior:
                    assert data['channels'].tolist()==LABELS
                    n=data['n']
                    np.testing.assert_array_equal(prior['duration'],40*n)
                    loc=int((p,v,row.run)==(2,4,1))
                    if loc:assert n[0]==165
                    xs=np.split(data['amp'],np.maximum(n-3,0).cumsum()[:-1])
                    signals.extend(xs[loc:])
                    paths.extend(np.vstack([np.zeros(2),xy[:h-1]]) for xy,h in zip(prior['xy'][loc:],n[loc:],strict=True))
                    full.append((np.full(len(n)-loc,run),n[loc:],prior['command'][loc:],prior['edge'][loc:]))
            yield Movement('Wang',p,v,j+1,*(np.concatenate(q) for q in zip(*full,strict=True)),signals,paths)

def blocks(base,ds,people):
    return (stg if ds=='Stieger' else wang)(base,people)
