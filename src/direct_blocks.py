"""Stieger, Forenzo publisher-only streams at original sample precision.
Examples and scoring tables are separated from the active control packet list.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd
from public_files import rows,ROOT
from direct_stieger import sha,ledger
from clock_exit import Epochs
from native_signal import DEFAULT
from packet_source import Example

@dataclass
class StreamBlock:
    dataset:str
    person:int
    visit:int
    group:int
    axis:str
    task:str
    route:str
    active:Epochs
    actual:np.ndarray
    initial:np.ndarray
    positions:list|None=None
    def tags(self):
        return dict(dataset=self.dataset,person=self.person,visit=self.visit,group=self.group,axis=self.axis,task=self.task)
    def first(self):
        a=self.active;j=np.flatnonzero(a.run==1)
        assert np.array_equal(j,np.arange(len(j)))
        return Example(**self.tags(),route=self.route,packets=a.x[:len(j)],prompt=a.command[j],initial=self.initial,
                       edge=self.actual[j])

@lru_cache(maxsize=1)
def files():
    return rows()

def split_record(person,visit,v):
    k=v['keys']
    assert np.array_equal(k[:,0],np.arange(len(k))) and (k[:,6]%40==0).all()
    n=k[:,6]//40
    a=np.split(v['amp'],n.cumsum()[:-1])
    knots=np.split(v['knots'],n.cumsum()[:-1])
    np.testing.assert_allclose(v['first'],np.stack([q[0] for q in knots]),rtol=0,atol=1.e-10)
    for task,axis in enumerate(('LR','UD','2D'),1):
        g=np.unique(k[k[:,1]==task,2]);assert len(g)==6
        for group,runs in enumerate(np.split(g,2),1):
            j=np.flatnonzero(np.isin(k[:,2],runs))
            r=k[j];run=r[:,2]-runs[0]+1
            assert (r[:,1]==task).all() and set(run)=={1,2,3}
            y=r[:,4];u=r[:,5]
            if task==2:y=y-2;u=np.where(u==0,0,u-2)
            cols=[0,1] if task==3 else [task-1]
            w=np.array([[-1.,1.],[-1.,-1.]])[cols]
            x=[a[i]@w.T for i in j];pos=[knots[i][:,cols] for i in j]
            epoch=Epochs(run,y,n[j],x,0,len(cols),151)
            yield StreamBlock('Stieger',person,visit,group,axis,'MI','H'*len(cols),epoch,u,DEFAULT,pos)

def stieger(cache,p,only=None):
    for (j,v),meta in sorted(files().items()):
        if j!=p or only is not None and v not in only:continue
        name=meta['name'];f=cache/Path(name).with_suffix('.npz')
        q=json.loads(f.with_suffix('.json').read_text())
        if not (q['source']==name and q['sha256']==ledger()[name]['sha256'] and q['derived']==sha(f)):
            raise ValueError('Derived file identity mismatch')
        with np.load(f) as src:yield from split_record(p,v,src)

@lru_cache(maxsize=1)
def forenzo_index():return pd.read_csv(ROOT/'results/S27/source.csv')
def forenzo(cache,p,limit=False):
    from precision_eval import sequences
    t=forenzo_index()
    if limit:t=t[t.slack==4000]
    for b in sequences(None,cache,t[t.person==p],False):
        yield StreamBlock('Forenzo',p,b.visit,b.part,b.axis,b.task,'H' if b.dim==1 else 'HV',b.projected('C'),b.actual,b.initial())
