"""S97. Independently advance candidates in 4095 native position units.
Use minimum distance to closed target rectangles, not the inverse solver's supports.
"""
import sys,math
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from repr_blocks import stieger
from physical_replay import replay
from reachability import clocks,vertical
from reach_witness import xy,ud
from contact_fast import native

def verify(mu,sd,path,dim):
    # Cartesian distances in the positive screen quadrant; explicit rectangle endpoints.
    def gap(v,lo,hi):
        return abs(max(lo,min(v,hi))-v)
    def update(current,x,center,width):
        z=(x-center)/width
        return min(3890.25,max(204.75,current+54.6*z))
    mu=list(map(float,mu));sd=list(map(float,sd))
    x=y=2047.5
    first={};radius=204.75
    min_before=math.inf
    for t,(l,r) in enumerate(path,1):
        if not (math.isfinite(l+r) and min(l,r)>=0):raise ValueError('Nonphysical input')
        if dim==2:x=update(x,r-l,mu[0],sd[0])
        y=update(y,-r-l,mu[-1],sd[-1])
        transverse_y=gap(y,1023.75,3071.25)
        transverse_x=gap(x,1023.75,3071.25)
        d=(math.hypot(gap(x,3767.4,4095.),transverse_y),
           math.hypot(gap(x,0.,327.6),transverse_y),
           math.hypot(gap(y,3767.4,4095.),transverse_x),
           math.hypot(gap(y,0.,327.6),transverse_x))
        distances=d if dim==2 else d[2:]
        delta=min(distances)-radius
        if t<len(path):min_before=min(min_before,delta)
        for k,eps in [('strict',0.),('roundoff',1.e-8)]:
            if k not in first and delta<=eps:first[k]=(distances.index(min(distances))+1,t)
    return first.get('strict'),first.get('roundoff'),min_before,-delta

def block(b,acc):
    s=replay(b)
    dim=b.dim
    if dim==1:
        t=vertical(s.mu[:,0],s.sd[:,0]);lo=hi=straight=t
        names=['up','down']
    else:
        c=clocks(s.mu,s.sd)
        lo,hi,straight=c.lower,c.upper,c.straight
        names=['right','left','up','down']
    for i,(m,w) in enumerate(zip(s.mu,s.sd,strict=True)):
        for j,k in enumerate(names):
            a,h,z=int(lo[i,j]),int(hi[i,j]),int(straight[i,j])
            if dim==1:path,mode=ud(m[0],w[0],j+1,a)
            else:path,mode=xy(m,w,j+1,a,h,z)
            code=j+1
            bucket=acc[b.axis,k,mode]
            bucket[0]+=1
            bucket[1]+=int(a<h)
            bucket[2]+=int(b.actual[i]==code and b.n[i]<a)
            if not path:
                bucket[3]+=int(a<=151)
                continue
            strict,math_result,before,inside=verify(m,w,path,dim)
            bucket[4]+=1
            bucket[5]+=int(strict!=(code,len(path)))
            bucket[6]+=int(math_result!=(code,len(path)))
            bucket[7]+=int(len(path)!=a)
            bucket[8]+=int(inside<1.e-8)
            bucket[9]+=len(path)
            bucket[10]=min(bucket[10],before)
            bucket[11]=min(bucket[11],inside)

def worker(job):
    base,overlay,p=job
    acc=defaultdict(lambda:[0]*10+[math.inf,math.inf])
    for b in stieger(base,p,overlay):
        if b.axis!='LR':block(b,acc)
    return dict(acc)
FIELDS=['states','original_gap','contradictions','no_witness_in_horizon','tested','strict_fail','math_fail',
        'not_at_lower','tangent','steps','min_before_gap','min_terminal_depth']
def run(base,overlay,dest,j):
    native()
    with ProcessPoolExecutor(max_workers=j) as pool:
        out=list(pool.map(worker,[(base,overlay,p) for p in range(1,63)]))
    rows=[dict(axis=a,direction=d,method=m,**dict(zip(FIELDS,z))) for q in out for (a,d,m),z in q.items()]
    t=pd.DataFrame(rows)
    group=t.groupby(['axis','direction','method'])
    totals=group[FIELDS[:10]].sum().join(group[FIELDS[10:]].min()).reset_index()
    totals[['min_before_gap','min_terminal_depth']]=totals[['min_before_gap','min_terminal_depth']].replace(np.inf,np.nan)
    assert totals.states.sum()==538200
    dest.mkdir(exist_ok=True,parents=True)
    totals.to_csv(dest/'paths.csv',index=False)
    print(totals.round(7).to_string(index=False))
    print(totals[FIELDS[:10]].sum())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
