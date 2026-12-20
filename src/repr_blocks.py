"""Aligned activity and prior intervals. Egress from this layer can omit labels and motion."""
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import pandas as pd
from representation_source import location,cache,ROOT
from public_files import rows
from controller import MAPS
from transport_replay import ledger
from clock_exit import Epochs
from task_representation import REPS

@lru_cache(maxsize=None)
def sources(ds):
    return pd.read_csv(ROOT/f'results/S72/source/{ds}.csv').set_index('source')

def data(base,ds,name):
    row=sources(ds).loc[name]
    f=location(base,ds,name)
    record=cache(f,row.sha256)
    assert record and record['updates']==row.updates
    with np.load(f) as z:
        power=z['steps'];pre=z['pre'];n=z['n']
        m=int(z['missing'])
        steps=np.split(power,np.maximum(0,n-m).cumsum()[:-1])
        assert len(n)==len(pre)==row.n and len(power)==row.updates
        assert m==(3 if ds=='Wang' else 0)
    return n,steps,pre

@dataclass
class TrialBlock:
    dataset:str
    person:int
    visit:int
    group:int
    axis:str
    task:str
    run:np.ndarray
    n:np.ndarray
    command:np.ndarray
    actual:np.ndarray
    steps:list
    pre:np.ndarray
    cap:int=151
    def __post_init__(self):
        self.dim=2 if self.axis=='2D' else 1
        self.missing=3 if self.dataset=='Wang' else 0
        self.key=self.dataset+'_'+self.axis
        assert self.axis in ('LR','UD','2D')
        assert len(self.steps)==len(self.pre)==len(self.actual)==len(self.command)==len(self.n)==len(self.run)
        assert np.all(np.diff(self.run)>=0) and self.run.min()==1 and self.run.max()==3
        assert (self.n>0).all() and (self.n<=self.cap).all()
        assert set(self.command)==set(range(1,2*self.dim+1))
        assert self.actual.min()>=(-1 if self.missing else 0) and self.actual.max()<=self.dim*2
        assert np.array_equal(np.maximum(0,self.n-self.missing),list(map(len,self.steps)))
    def meta(self):
        return dict(dataset=self.dataset,person=self.person,visit=self.visit,group=self.group,axis=self.axis,task=self.task)
    def weights(self):
        raw=MAPS['sum' if self.task=='MIOSA' else self.task]
        return np.array(raw,float)[{'LR':[0],'UD':[1],'2D':[0,1]}[self.axis],:self.steps[0].shape[-1]]
    def project(self,rep,w=None,training=False):
        i=REPS.index(rep)
        if w is None:w=self.weights()
        last=int(sum(self.run<=2)) if training else len(self.run)
        z=np.concatenate(self.steps[:last])[:,i//2].astype(float)
        if i%2==0:z=np.sqrt(z)
        x=z@w.T
        q=np.split(x,np.maximum(0,self.n[:last]-self.missing).cumsum()[:-1])
        return Epochs(self.run[:last],self.command[:last],self.n[:last],q,self.missing,self.dim,self.cap)
    def early(self,rep,w=None):
        if self.missing:raise ValueError('No pre-movement EEG')
        if w is None:w=self.weights()
        i=REPS.index(rep)
        return self.pre[:,:,i%2,i//2].astype(float)@w.T

@lru_cache(maxsize=1)
def stieger_files():
    return rows()

def stieger(base,p,correction=None):
    for (j,v),m in sorted(stieger_files().items()):
        if j!=p:continue
        n,x,a=data(base,'Stieger',m['name'])
        if correction is not None:
            file=Path(correction)/Path(m['name']).with_suffix('.npz').name
            if file.exists():
                from stieger_eeg import digest
                import json
                rec=json.loads(file.with_suffix('.json').read_text())
                assert rec['derived']==digest(file)
                assert sources('Stieger').loc[m['name'],'sha256']==rec['sha256']
                with np.load(file) as z:
                    np.testing.assert_array_equal(n,z['n'])
                    x=np.split(z['steps'],n.cumsum()[:-1])
                    a=z['pre']
        with np.load(base/f'spectral/V{v:02d}/S{p:02d}.npz') as q:k=q['keys']
        np.testing.assert_array_equal(k[:,6],n*40)
        for task,axis in enumerate(('LR','UD','2D'),1):
            r=np.unique(k[k[:,1]==task,2])
            for b,g in enumerate(np.split(r,2),1):
                ix=np.flatnonzero(np.isin(k[:,2],g))
                assert np.all(k[ix,1]==task)
                z=k[ix];y=z[:,4];u=z[:,5]
                if axis=='UD':
                    y=y-2;u=np.where(u==0,0,u-2)
                yield TrialBlock('Stieger',p,v,b,axis,'MI',z[:,2]-g[0]+1,n[ix],y,u,[x[i] for i in ix],a[ix])

@lru_cache(maxsize=2)
def old(ds):return pd.read_csv(ROOT/f'results/S31/source/{ds.lower()}.csv')

def kim(base,p):
    d=old('Kim')
    for r in d[d.allowed&(d.person==p)].itertuples():
        n,x,a=data(base,'Kim',r.source)
        with np.load(base/'kim'/Path(r.source).with_suffix('.npz')) as q:
            np.testing.assert_array_equal(q['duration'],40*n);y=q['command'];u=q['edge']
            for j,ix in enumerate(np.split(np.arange(len(n)),4)):
                axis='UD' if j%2 else 'LR'
                assert np.all(q['axis'][ix]==axis)
                yield TrialBlock('Kim',p,r.visit,j//2+1,axis,'MI',np.repeat([1,2,3],25),n[ix],
                    y[ix],u[ix],[x[i] for i in ix],a[ix])

def wang(base,p):
    d=old('Wang')
    for (v,ax),g in d[d.person.eq(p)&d.use.eq('candidate')].groupby(['visit','axis']):
        assert g.gaps.sum()==0
        g=g.sort_values('run')
        for b in [1,2]:
            parts=[];x=[]
            for j,r in enumerate(g.iloc[3*b-3:3*b].itertuples(),1):
                assert r.run==3*b-3+j
                n,z,a=data(base,'Wang',r.source)
                with np.load(base/'wang'/Path(r.source).with_suffix('.npz').name) as q:
                    np.testing.assert_array_equal(q['duration'],40*n)
                    skip=int((p,v,r.run,ax)==(2,4,1,'2D'))
                    if skip:assert n[0]==165
                    parts.append((np.full(len(n)-skip,j),n[skip:],q['command'][skip:],q['edge'][skip:],a[skip:]))
                    x.extend(z[skip:])
            run,n,y,u,a=(np.concatenate(v) for v in zip(*parts,strict=True))
            yield TrialBlock('Wang',p,v,b,ax,'MI',run,n,y,u,x,a)

@lru_cache(maxsize=1)
def fer_files():
    return ledger(ROOT/'results/S27/source.csv')

def forenzo(base,p):
    src,groups=fer_files()
    for g in groups[groups.status.eq('usable')&groups.person.eq(p)].itertuples():
        rows=src[(src.person==p)&(src.session==g.visit)&(src.axis==g.axis)&(src.task==g.task)].sort_values('native_run')
        parts=[];x=[]
        assert len(rows)==3
        for j,r in enumerate(rows.itertuples(),1):
            n,z,a=data(base,'Forenzo',r.source)
            with np.load(base/f'ferspec/P{p:02d}'/Path(r.source).with_suffix('.npz').name) as q:
                np.testing.assert_array_equal(q['duration'],40*n)
                parts.append((np.full(len(n),j),n,q['command'],q['edge'],a))
                x.extend(z)
        run,n,y,u,a=(np.concatenate(v) for v in zip(*parts,strict=True))
        cap=151 if g.axis=='2D' or g.task=='MI' else 226
        yield TrialBlock('Forenzo',p,g.visit,1,g.axis,g.task,run,n,y,u,x,a,cap)
READERS={'Wang':wang,'Stieger':stieger,'Kim':kim,'Forenzo':forenzo}

def jobs(base):
    for ds,m in [('Stieger',62),('Wang',8),('Forenzo',25)]:
        for p in range(1,m+1):yield base,ds,p
    for p in sorted(old('Kim').query('allowed').person.unique()):yield base,'Kim',int(p)
