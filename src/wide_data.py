"""Full shared montage streams for 2D controls. Read back source and derived identities."""
from dataclasses import dataclass,fields
from pathlib import Path
import json
import numpy as np
import pandas as pd
from inverse_projection import Design
from public_files import ROOT
from stieger_eeg import digest
from scalp import LABELS,BANDS
from scalp_source import output
from stream_input import split
from transport_replay import ledger
from controller import MAPS

SIX=['C3','C4','P3','P4','PZ','POZ']
SMALL=np.array([LABELS.index(s) for s in SIX])
OTHER=np.setdiff1d(np.arange(62),SMALL)

def load(base,ds,name,h):
    path=output(base,ds,name)
    z=json.loads(path.with_suffix('.json').read_text())
    assert z['name']==name and z['sha256']==h and z['derived']==digest(path)
    with np.load(path) as q:
        assert q['channels'].tolist()==LABELS and tuple(q['centers'])==BANDS
        n=q['n'];y=q['command']
        assert len(y)==len(n)==z['trials']
        pre=q['pre'];steps=q['steps']
        assert pre.shape==(len(n),3,62,3) and steps.shape==(n.sum(),62)
    return n,y,pre,steps

@dataclass
class Block:
    person:int
    visit:int
    block:int
    run:np.ndarray
    n:np.ndarray
    command:np.ndarray
    actual:np.ndarray
    pre:np.ndarray
    steps:list
    def __post_init__(self):
        assert len(self.run)==len(self.n)==len(self.command)==len(self.actual)==len(self.steps)
        assert np.all(self.run[-25:]==3) and np.all(self.run[-50:-25]==2)
        assert set(self.command[self.run==1])=={1,2,3,4}
        assert (np.array(list(map(len,self.steps)))==self.n).all()

def stg_blocks(base,people):
    records=pd.read_csv(ROOT/'results/S28/early_source/source.csv').set_index('name')
    for p in people:
        for v in range(1,5):
            name=f'S{p}_Session_{v}.mat'
            n,y,pre,x=load(base,'Stieger',name,records.loc[name].sha256_original)
            with np.load(base/f'spectral/V{v:02d}/S{p:02d}.npz') as q:
                k=q['keys'];k=k[k[:,1]==3]
            assert np.array_equal(k[:,4],y) and np.array_equal(k[:,6],n*40)
            a=np.split(x,n.cumsum()[:-1])
            for j in (0,1):
                sl=slice(j*75,(j+1)*75)
                yield Block(p,v,j+1,k[sl,2]-k[sl,2].min()+1,n[sl],y[sl],k[sl,5],pre[sl],a[sl])

def fer_blocks(base,people,task):
    src,table=ledger(ROOT/'results/S27/source.csv')
    used=table[(table.status=='usable')&(table.axis=='2D')&table.person.isin(people)&(table.task==task)]
    for g in used.itertuples():
        batch=src[(src.person==g.person)&(src.session==g.visit)&(src.axis=='2D')&(src.task==task)].sort_values('native_run')
        assert len(batch)==3
        parts=[];steps=[]
        for j,f in enumerate(batch.itertuples(),1):
            n,y,pre,x=load(base,'Forenzo',f.source,f.sha256)
            path=base/f'ferspec/P{g.person:02d}'/Path(f.source).with_suffix('.npz').name
            with np.load(path) as q:
                assert np.array_equal(q['command'],y) and np.array_equal(q['duration'],40*n)
                u=q['edge']
            parts.append((np.full(len(y),j),n,y,u,pre))
            steps.extend(np.split(x,n.cumsum()[:-1]))
        yield Block(g.person,g.visit,1,*(np.concatenate(q) for q in zip(*parts)),steps)

def streams(base,key,people):
    return stg_blocks(base,people) if key['dataset']=='Stieger' else fer_blocks(base,people,key['task'])

def plans():
    index=0
    for ds,task in [('Forenzo',x) for x in sorted(['MI','MIOSA','MIOSA1','MIOSA2','OSA'])]+[('Stieger','MI')]:
        for s in (['primary','reverse'] if ds=='Forenzo' else ['primary']):
            if ds=='Forenzo':
                odd=s=='primary'
                a=[p for p in range(1,26) if p%2==int(odd)];b=[p for p in range(1,26) if p not in a]
            else:a,b=split()
            assert not set(a)&set(b)
            yield dict(dataset=ds,task=task,split=s),a,b,'H' if ds=='Stieger' else 'own',420000+index
            index+=1

def design_block(stream,run,reference,columns=None):
    # Every moment comes from a previous completed trial. Build only the required window.
    if columns is None:columns=np.arange(62)
    d=len(columns)
    past=[np.empty((0,d)) for _ in range(4)]
    means=np.zeros((4,d));moment=np.zeros((4,d,d))
    start=np.flatnonzero(stream.run==run)[0]
    g=np.empty((25,2,d));c=np.empty((25,2,d,d))
    for i in range(start+25):
        j=stream.command[i]-1
        x=stream.steps[i][:,columns].astype(float)
        if i>=start:
            for k in range(2):
                r=2*k if reference=='own' else 0
                assert min(len(past[r]),len(past[r+1]))>0
                m=(means[r]+means[r+1])/2
                C=(moment[r]+moment[r+1])/2
                g[i-start,k]=x.sum(axis=0)-len(x)*m
                c[i-start,k]=C-m[:,None]*m[None,:]
        v=np.concatenate([past[j],x])[-750:]
        past[j]=v.copy();means[j]=v.mean(0);moment[j]=(v.T@v)/len(v)
    return g,c

@dataclass
class Table:
    design:Design
    request:np.ndarray
    person:np.ndarray
    actual:np.ndarray

def materialize(blocks,run,reference):
    d={}
    for number,b in enumerate(blocks):
        g,c=design_block(b,run,reference)
        i=b.run==run
        d[number]=(g,c,np.full(25,number),b.n[i]<151,b.command[i],np.full(25,b.person),b.actual[i])
    a=[np.concatenate(row) for row in zip(*d.values())]
    return Table(Design(*a[:4]),*a[4:])

def sub(data,indices):
    return Design(data.g[:,:,indices],data.cov[:,:,indices,:][:,:,:,indices],data.block,data.early)

def template(task):
    w=np.zeros((2,62))
    w[:,SMALL]=np.array(MAPS['sum' if task=='MIOSA' else task])
    return w
