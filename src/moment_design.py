"""Freeze waveform-free, answer-free candidate matrices for S287."""
from pathlib import Path
import sys,os,re
from hashlib import sha256
import numpy as np
import pandas as pd
from attention_design import tables,DATA,ROOT,unpack
from difference_code import matrix
from hidden_moment import pairs,center,certificate

def speller(base):
    """Read only the unit separator, group and membership modulo 100.
    Remove the target-encoding hundreds digit directly at label parsing.
    Use only one 2017 copy of the display, without target dictionaries.
    """
    src=base/'s282aux/nm000199/sourcedata/subject01'
    for run in range(1,9):
        data=[];group=[]
        for line in (src/f'matrixSpeller_Block1_Run{run}.vmrk').read_bytes().splitlines():
            m=re.match(rb'Mk[0-9]+=Stimulus,S *([0-9]+),',line)
            if not m:continue
            v=int(m[1])
            if v in (21,22):
                group.append(v);data.append(set())
            if 100<v<300:data[-1].add(v%100)
        assert len(group)==len(data)==476 and all(len(a)==12 for a in data)
        masks=[sum(1<<(v-1)for v in a)for a in data]
        for j in range(7):
            i=(run-1)*7+j
            if i>=50:return
            sl=slice(68*j,68*(j+1));g=np.array(group[sl])
            b,_=matrix(masks[sl],g)
            assert b.shape==(68,32)
            yield f'P{i:02}',b,g

def rsvp(base):
    """One example per distinct pair of 2-back masks. Ignore response fields."""
    cases=set()
    for k in DATA:
        for _,raw in tables(base,k):
            z=unpack(raw)[['objectstimnumber','letterstimnumber']].to_numpy(int).reshape(-1,36,2)
            a=np.zeros_like(z,dtype=np.int8)
            a[:,2:]=z[:,2:]==z[:,:-2]
            for u in a:cases.add(u.tobytes())
    for i,raw in enumerate(sorted(cases)):
        yield f'R{i:02}',np.frombuffer(raw,dtype=np.int8).reshape(36,2),np.ones(36,int)

def prep(base):
    d=base/'s287templates';d.mkdir(parents=True,exist_ok=True)
    for tag,B,g in [*speller(base),*rsvp(base)]:
        np.savez(d/(tag+'.npz'),columns=B,group=g)
    assert len(list(d.glob('P*.npz')))==50 and len(list(d.glob('R*.npz')))==56
    print('frozen designs',len(list(d.glob('*.npz'))))

def describe(tag,b,g,save):
    x=pairs(b)
    m=center(g);n=np.linalg.norm(x@m,axis=1)
    nz=n>1.e-11
    y=x[nz]@m/n[nz,None] if nz.any()else None
    res=[];pack=dict(group=g,columns=b)
    if nz.any():
        rays=np.unique(np.round(np.vstack([y,-y]),10),axis=0)
        assert len(rays)==2*nz.sum()
    for control,lag in [('full',True),('diagonal',False)]:
        c=certificate(x,g,lag)
        pack[control]=c.kernel;pack[control+'_pi']=c.mixture
        if lag:pack.update(plain=c.plain,pooled=c.pooled)
        mean=np.mean(np.sum((y@c.kernel)*y,1))if nz.any()else 0
        res.append(dict(study='speller'if tag[0]=='P'else 'RSVP',design=tag,control=control,n=len(g),
            signals=nz.sum(),min_energy=(n**2).min(),max_energy=(n**2).max(),rank=c.rank,
            plain=c.plain_lo,pooled=c.pooled_lo,optimized=c.lo,upper=c.hi,gap=c.gap,
            average=mean,active=(c.mixture>1.e-8).sum(),error=c.err))
    np.savez_compressed(save/(tag+'.npz'),**pack)
    return res

def run(base):
    dst=base/'s287kernels';dst.mkdir(parents=True,exist_ok=True)
    path=ROOT/'results/S287';path.mkdir(exist_ok=True)
    out=[]
    for f in sorted((base/'s287templates').glob('*.npz')):
        with np.load(f,allow_pickle=False)as z:
            assert set(z.files)=={'columns','group'}
            out.extend(describe(f.stem,z['columns'],z['group'],dst))
    d=pd.DataFrame(out)
    d.to_csv(path/'certificates.csv',index=False)
    d['nonzero']=d.signals>0
    q=d.groupby(['study','control','nonzero']).agg(n=('design','size'),
        signals=('signals','sum'),low=('optimized','min'),median=('optimized','median'),
        high=('optimized','max'),pooled_min=('pooled','min'),pooled_median=('pooled','median'),
        gap=('gap','max'),err=('error','max'),benefit=('optimized',lambda v:(v>d.loc[v.index,'pooled']+1.e-9).sum()))
    q.to_csv(path/'geometry.csv');print(q.to_string())
if __name__=='__main__':dict(prep=prep,run=run)[sys.argv[2]](Path(sys.argv[1]))
