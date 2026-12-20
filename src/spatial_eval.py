"""S95. Blind calibration on the two initial 1D runs followed by all other trials."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from marked_source import load,SITES,CONFLICTS
from marked_eval import montage,index,substitute,assess
from stieger_eeg import digest
from exit_balance import paths
from repr_blocks import stieger
from spatial_inverse import build,quarter
from contact_fast import native
from cursor import binding
from rekernel import compiled
from burg_attribution import native as adjoint

def expand(folder,r,keys,z):
    f=folder/'original'/r['source']
    assert digest(f)==r['sha256']
    b=loadmat(f,variable_names=['BCI'],squeeze_me=True,struct_as_record=False)['BCI']
    labels=[str(q).upper() for q in b.chaninfo.label]
    extra=[k for k in labels if k not in SITES]
    names=SITES+extra
    order=np.array([labels.index(q) for q in names])
    wave=np.empty((len(order),z.shape[1]),'f')
    start=0
    for a,n in zip(b.data,keys[:,6],strict=True):
        wave[:,start:start+120+n]=a[order,3880:4000+n]
        start+=120+n
    assert start==wave.shape[1]
    np.testing.assert_array_equal(wave[:10],z)
    return wave,names

def calibration(base,blocks,keys,data):
    for b in blocks:
        if b.group!=1 or b.axis=='2D':continue
        pos=np.split(index(b,keys),b.n.cumsum()[:-1])
        path=paths(base,b,True)
        for i in np.flatnonzero(b.run==1):
            if b.n[i]<4:continue
            # first difference from center through all but the final movement
            v=np.diff(path[i][:-1,0])
            x=data[:,pos[i][:-1,None]+np.arange(160)]
            yield x,v,b.axis

def evaluate(base,blocks,keys,data,W):
    # Keep one mixed wave at native f32 precision, as in S72.
    wave=np.zeros((2,data.shape[1]),dtype='f')
    for i,w in enumerate(W):
        nonzero=np.flatnonzero(w)
        for k in range(0,len(wave[i]),250000):
            a=data[nonzero,k:k+250000].astype(float)
            wave[i,k:k+250000]=w[nonzero]@a
    out=[]
    for b in blocks:
        q=substitute(b,wave,keys)
        d=assess(base,q)
        stage=np.where((b.group==1)&(d.run==1),'calibration','held_1D') if b.dim==1 else 'held_2D'
        out.append(d.assign(stage=stage,axis=b.axis))
    return pd.concat(out,ignore_index=True).drop(columns='run').groupby(['stage','axis']).sum().reset_index()

def unit(job):
    base,folder,r=job;p=r['person'];v=r['visit']
    conflict=(p,v) in CONFLICTS
    z,k,flag=load(folder,r)
    ref=np.any(flag.reshape(2,5),axis=1)
    assert ref.sum()==1
    j=int(ref[1]);center=5*j
    blocks=[b for b in stieger(base,p) if b.visit==v]
    scores=[];weights=[];optim=[]
    W0=montage(flag,'remove')
    for width in ([10,62] if conflict else [10]):
        data,names=expand(folder,r,k,z) if width==62 else (z,SITES)
        W=np.pad(W0,((0,0),(0,width-10)))
        for reverse in ([False,True] if conflict else [False]):
            tags=dict(person=p,visit=v,domain=width,reverse=reverse,center=names[center],
                      sample='conflict' if conflict else 'control')
            fit=build(calibration(base,blocks,k,data),W[1-j],j,center,reverse)
            row,opt=fit.fit(W[j])
            del fit
            optim.append(dict(**tags,**opt))
            for site,start,w,h in zip(names,W[j],row,quarter(row),strict=True):
                weights.append(dict(**tags,site=site,initial=start,estimated=w,lattice=h))
            for method,values in [('continuous',row),('lattice',quarter(row))]:
                learned=W.copy()
                learned[j]=values
                scores.append(evaluate(base,blocks,k,data,learned).assign(**tags,method=method))
        if width==62:del data
    print('completed',r['source'],len(optim),'fits',flush=True)
    return pd.concat(scores,ignore_index=True),pd.DataFrame(weights),pd.DataFrame(optim)
def run(base,folder,dest,j):
    compiled();native();adjoint();binding()
    t=pd.read_csv(dest.parent/'S94/source/members.csv')
    with ProcessPoolExecutor(max_workers=j) as pool:
        res=list(pool.map(unit,[(base,folder,r) for r in t.to_dict('records')]))
    s,a,k=[pd.concat(q,ignore_index=True) for q in zip(*res,strict=True)]
    dest.mkdir(exist_ok=True,parents=True)
    for name,z in [('scores',s),('weights',a),('optimization',k)]:z.to_csv(dest/(name+'.csv'),index=False)
    print(k[k['sample']=='conflict'][['person','domain','reverse','calibration_trials','start','objective','iterations','converged']].round(6).to_string(index=False))
    print(a[(a['sample']=='conflict')&~a.reverse&(a.lattice!=0)].groupby(['person','domain'])['site'].agg(list).to_string())
    print(s[(s['sample']=='conflict')&(s.stage=='held_2D')][['person','domain','reverse','method','trials','exact','correct','matched','measured','contradictions']].to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
