"""Experimental blocks for timing-only prompt order identification."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from native_signal import Axes,simulate,DEFAULT
from public_files import ROOT
from repr_blocks import stieger,kim
from memory_boundary import law
from precision_eval import sequences
from permutation_clock import Clocks

@dataclass
class Example:
    dataset:str
    person:int
    visit:int
    group:int
    axis:str
    task:str
    route:str
    packets:list
    prompt:np.ndarray
    initial:np.ndarray
    edge:object=None
    def fields(self):
        return dict(dataset=self.dataset,person=self.person,visit=self.visit,group=self.group,axis=self.axis,task=self.task,route=self.route)
    def engine(self):return Clocks(self.packets,self.route,self.initial)

def synth(seed,route):
    """Independent commands and latent driving processes, no cue signal."""
    d=len(route)
    rng=np.random.default_rng([20261221,seed,('H','HH','HV').index(route)])
    cmd=np.concatenate([rng.permutation(np.arange(1,1+2*d)) for _ in range(13)])[:25]
    eps=rng.normal(size=(25,151,4))*np.sqrt(1-.9**2)
    eps[:,0]/=np.sqrt(1-.9**2)
    amp=np.exp(-1+.35*lfilter([1],[1,-.9],eps,axis=1))
    left,right=amp[:,:,:2].transpose(2,0,1)
    x=right-left
    y=-amp[:,:,2:4].sum(-1) if route=='HV' else -(left+right)
    latent=np.stack([x,y],axis=2)[:,:,:d]
    h=Axes(route=route);packets=[];edge=[]
    for raw,k in zip(latent,cmd,strict=True):
        side,tick=simulate(raw,h.affine());edge.append(side)
        if tick<0:raise ArithmeticError('Degenerate synthetic history')
        packets.append(raw[:tick].copy());h.consume(k,packets[-1])
    return Example('Simulated',seed,1,1,'LR' if route=='H' else '2D','independent',route,packets,cmd,DEFAULT,np.array(edge))

def examples(job):
    base,correction,ds,p=job
    if ds=='Simulated':
        for seed in range(p,p+16):
            for route in ('H','HH','HV'):yield synth(seed,route)
        return
    if ds=='Forenzo':
        src=pd.read_csv(ROOT/'results/S27/source.csv')
        for b in sequences(base,base/'fer107',src[(src.person==p)&(src.slack==4000)],False):
            a=b.projected('C')
            ix=a.run==1
            yield Example(ds,p,b.visit,b.part,b.axis,b.task,'H' if b.dim==1 else 'HV',
                       a.x[:ix.sum()],a.command[ix],b.initial(),b.actual[ix])
        return
    it=stieger(base,p,correction) if ds=='Stieger' else kim(base,p)
    for b in it:
        rep,rule=law(b)
        a=b.project(rep);ix=b.run==1
        sample='Kim_practice' if ds=='Kim' and b.visit==1 and b.group==1 else ds
        yield Example(sample,p,b.visit,b.group,b.axis,b.task,rule[1],a.x[:ix.sum()],a.command[ix],DEFAULT,b.actual[ix])

def jobs(base,correction):
    for ds,n in [('Stieger',62),('Forenzo',25),('Kim',37)]:
        for p in range(1,n+1):yield base,correction,ds,p
    for p in range(1,513,16):yield base,correction,'Simulated',p
