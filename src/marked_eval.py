"""S94. Fixed spatial ablations, in the raw signal before the nonlinear spectral step."""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from marked_source import load,CONFLICTS,SITES
from repr_blocks import stieger
from physical_replay import replay
from reach_eval import calculate
from reach_cold import coordinates
from rekernel import burg,compiled
from contact_fast import native
from cursor import binding

def montage(mark,mode):
    if mode not in ('native','remove','redistribute'):raise ValueError('Unknown ablation')
    M=np.zeros((2,10))
    for j in range(2):
        center=5*j
        M[j,center]=1.
        other=center+np.arange(1,5)
        if mode!='native':other=other[~mark[other]]
        if not len(other):raise ValueError('Empty reference')
        M[j,other]=-1./(len(other) if mode=='redistribute' else 4)
    return M

def identify(b,keys):
    code=['LR','UD','2D'].index(b.axis)+1
    g=np.unique(keys[keys[:,1]==code,2])
    take=np.flatnonzero(np.isin(keys[:,2],np.split(g,2)[b.group-1]))
    assert np.array_equal(keys[take,6],b.n*40)
    assert np.array_equal(keys[take,4],b.command+(2 if code==2 else 0))
    return take
def index(b,keys):
    take=identify(b,keys)
    start=np.r_[0,(keys[:,6]+120).cumsum()[:-1]]
    i=np.repeat(np.arange(len(take)),b.n)
    within=np.arange(len(i))-np.r_[0,b.n.cumsum()[:-1]][i]
    return start[take[i]]+40*within

def substitute(b,wave,keys,check=False):
    pos=index(b,keys)
    z=burg(wave,pos[:,None]+np.arange(2)*wave.shape[1],2 if b.axis=='LR' else 1).astype('f')
    slot=2 if b.axis=='LR' else 1
    ref=np.concatenate(b.steps)
    if check:np.testing.assert_array_equal(z,ref[:,slot])
    ref[:,slot]=z
    return replace(b,steps=np.split(ref,b.n.cumsum()[:-1]))
def assess(base,b):
    m=replay(b)
    side,tick=m.prediction.T
    out=pd.DataFrame(dict(run=b.run,trials=1,exact=(side==b.actual)&(tick==b.n),
           correct=side==b.actual,active=b.n,measured=0,matched=0,error=0.,contradictions=0,blocked_hits=0))
    for col in coordinates(base,b,m):
        out['measured']+=col.present
        out['matched']+=col.matched
        out['error']+=col.error
    if b.axis!='LR':
        for z in calculate(b):
            out['contradictions']+=z.violations
            out['blocked_hits']+=z.blocked_hit
    return out
def unit(job):
    base,folder,r=job
    p,v=r['person'],r['visit']
    data,keys,mark=load(folder,r)
    blocks=[b for b in stieger(base,p) if b.visit==v]
    rows=[]
    for mode in ('native','remove','redistribute'):
        wave=np.ascontiguousarray(montage(mark,mode)@data.astype(float),dtype=np.float32)
        for b in blocks:
            q=substitute(b,wave,keys,mode=='native')
            score=assess(base,q)
            rows.append(score.assign(axis=b.axis,group=b.group,method=mode))
    d=pd.concat(rows,ignore_index=True).groupby(['axis','group','run','method']).sum().reset_index()
    return d.assign(person=p,visit=v,marked=r['electrodes'],sample='conflict' if (p,v) in CONFLICTS else 'control')
def run(base,folder,dest,j):
    compiled();native();binding()
    t=pd.read_csv(dest/'source/members.csv')
    with ProcessPoolExecutor(max_workers=j) as pool:
        data=pd.concat(pool.map(unit,[(base,folder,r) for r in t.to_dict('records')]),ignore_index=True)
    fields=['trials','exact','correct','active','measured','matched','error','contradictions','blocked_hits']
    keys=['sample','person','visit','marked','method']
    scores=data.groupby(keys)[fields].sum().reset_index()
    scores['positions']=100*scores.matched/scores.measured
    scores['mae']=scores.error/scores.measured
    data.to_csv(dest/'runs.csv',index=False)
    scores.to_csv(dest/'scores.csv',index=False)
    print(scores.pivot(index=keys[:-1],columns='method',values='exact').to_string())
    print(scores[scores['sample']=='conflict'].round(4).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
