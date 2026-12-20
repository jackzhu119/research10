"""S96. Identify each arm from one trajectory then verify every other trial without refits."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import tempfile,sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from cold_inverse import select
from public_files import rows,download
from marked_source import load,SITES
from marked_eval import identify,assess,substitute
from repr_blocks import stieger
from exit_balance import paths
from rekernel import compiled
from contact_fast import native
from cursor import binding

FIELDS=['trials','exact','correct','active','measured','matched','error','contradictions','blocked_hits']
def read(base,folder,r,tmp):
    p,v=r['person'],r['visit']
    path=folder/'original'
    f,h=download(path if (path/r['source']).exists() else tmp,rows()[p,v])
    if h!=r['sha256']:raise ValueError('Raw digest mismatch')
    d=loadmat(f,variable_names=['BCI'],squeeze_me=True,struct_as_record=False)['BCI']
    labels=[str(x).upper() for x in d.chaninfo.label]
    assert len(set(labels))==62
    return d,labels
def unit(job):
    base,folder,r=job
    p,v=r['person'],r['visit']
    reference,keys,_=load(folder,r)
    blocks=[b for b in stieger(base,p) if b.visit==v]
    first=next(b for b in blocks if b.axis=='2D' and b.group==1)
    i=identify(first,keys)[0]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:d,names=read(base,folder,r,Path(tmp))
    assert int(d.TrialData[i].resultind)-4001==first.n[0]*40
    seq=d.data[i][:,3880:4000+first.n[0]*40]
    obs=paths(base,first,True)[0][1:]+2047.5
    learned,codes=select(seq,obs,names)
    # Read only channels needed for transfer, with S94 verification on the nominal channels.
    nominal=[names.index(s) for s in SITES]
    ix=np.union1d(nominal,np.flatnonzero(np.any(learned!=0,axis=(0,1))))
    z=np.concatenate([x[ix,3880:4000+n] for x,n in zip(d.data,keys[:,6],strict=True)],axis=1)
    del d
    np.testing.assert_array_equal(z[np.searchsorted(ix,nominal)],reference)
    q=np.ascontiguousarray(z,dtype='d')
    rec=[]
    for mode,W in enumerate(learned):
        wave=np.ascontiguousarray(W[:,ix]@q,dtype='f')
        for b in blocks:
            h=substitute(b,wave,keys)
            t=assess(base,h)
            stage=np.full(len(t),'other_1D' if b.dim==1 else 'other_2D',dtype=object)
            if b.group==1 and b.dim==2:stage[0]='calibration'
            t=t.assign(stage=stage,axis=b.axis,group=b.group,reverse=bool(mode))
            rec.append(t)
    check=pd.DataFrame(codes).assign(person=p,visit=v)
    cases=pd.concat(rec,ignore_index=True).groupby(['axis','group','run','reverse','stage'])[FIELDS].sum().reset_index()
    print(r['source'],'done',flush=True)
    return check,cases.assign(person=p,visit=v)
def run(base,folder,dest,j):
    native();binding();compiled()
    t=pd.read_csv(dest.parent/'S94/source/members.csv')
    with ProcessPoolExecutor(max_workers=j) as pool:
        out=list(pool.map(unit,[(base,folder,r) for r in t.to_dict('records')]))
    a,z=[pd.concat(q,ignore_index=True) for q in zip(*out,strict=True)]
    assert len(a)==56 and (a.candidates==233).all()
    s=z.groupby(['person','visit','reverse','stage'])[FIELDS].sum().reset_index()
    assert s.trials.sum()==12600
    dest.mkdir(exist_ok=True,parents=True)
    for key,d in [('sensors',a),('runs',z),('scores',s)]:d.to_csv(dest/(key+'.csv'),index=False)
    print(a.query('not reverse').pivot(index=['person','visit'],columns='center',values='choice').to_string())
    print(s.groupby(['reverse','stage'])[FIELDS].sum().round(2).to_string())
    print(s.query("not reverse and person in [15,35]").round(2).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
