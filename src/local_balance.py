"""S138. Diagnose designs without using model performance."""
from pathlib import Path
import sys
from scipy.io import loadmat
import pandas as pd
import numpy as np
from cross_site import all_subjects
from multisite_source import native_path

def cohorts(roots):
    seen=set()
    for root in roots:
        for ds,p,v in all_subjects(root):
            if (ds,p) in seen:raise ValueError('Study repeated')
            seen.add((ds,p))
            yield ds,p,v

def segments(v,scope):
    if scope=='run':keys=[v['visit'],v['run']]
    elif scope=='day':keys=[v['visit']]
    elif scope=='person':keys=[]
    else:raise ValueError
    starts=np.zeros(len(v['y'])-1,bool)
    for k in keys:starts|=np.diff(k)!=0
    yield from np.split(np.arange(len(v['y'])),np.flatnonzero(starts)+1)

def diagnose(y):
    y=np.asarray(y,dtype=int)
    if not (len(y) and set(y)<={0,1}):raise ValueError('Only binary signs')
    n=len(y);h=n//2
    paired=(y[1::2]!=y[:2*h:2])
    shifted=(y[1:-1:2]!=y[2::2])
    delta=2*y-1
    return dict(streams=1,n=n,pairs=h,opposite=paired.sum(),bad=h-paired.sum(),offset=len(shifted),
                shifted=shifted.sum(),odd=n%2,perfect_prefix=int(paired.all()),
                complete=int(n%2==0 and paired.all()),exact=int(delta.sum()==0),
                halves=int(delta[:h].sum()==0 and delta[h:].sum()==0),peak=int(np.abs(np.cumsum(delta)).max()))

def four(file,person,v):
    rows=[]
    for day in [1,2]:
        for j,phase in enumerate(['calibration','feedback'],1):
            path=native_path(file,'ZJU',f'sub-{person:02}/s{day}_{phase}.mat')
            y=loadmat(path,simplify_cells=True,variable_names=['labels'])['labels']
            keep=(v['visit']==day)&(v['run']==j)
            np.testing.assert_array_equal(v['y'][keep],y[y<=2]-1)
            good=np.all(np.sort(y.reshape(-1,4),axis=1)==np.arange(1,5),axis=1)
            shifted=np.all(np.sort(y[1:-3].reshape(-1,4),axis=1)==np.arange(1,5),axis=1)
            rows.append(dict(phase=phase,files=1,total=len(good),permutation=good.sum(),
                             exact=int(good.all()),offset=len(shifted),shifted=shifted.sum()))
    return rows

def run(direct,roots,dest):
    sample=[];confirm=[]
    for ds,p,v in cohorts(roots):
        if ds=='ZJU':confirm.extend(four(direct,p,v))
        for scope in ['run','day','person']:
            for ix in segments(v,scope):
                sample.append(dict(dataset=ds,person=p,day=v['visit'][ix[0]],scope=scope,**diagnose(v['y'][ix])))
    t=pd.DataFrame(sample)
    g=t.groupby(['scope','dataset']);r=g[['streams','n','pairs','opposite','bad','offset','shifted','odd','perfect_prefix',
        'complete','exact','halves']].sum()
    r['peak']=g.peak.max();r['people']=g.person.nunique()
    r['opposite_rate']=r.opposite/r.pairs;r['shifted_rate']=r['shifted']/r.offset
    for u,key in [('people',['person']),('visits',['person','day'])]:
        h=t[t.scope=='run'].groupby(['dataset',*key])
        z=h.complete.min()
        r.loc['run',u+'_all_complete']=z.groupby(level=0).sum().reindex(r.loc['run'].index).to_numpy()
        r.loc['run',u+'_with_exception']=(1-z).groupby(level=0).sum().reindex(r.loc['run'].index).to_numpy()
    assert r.loc['run','n'].sum()==73802
    dest.mkdir(exist_ok=True,parents=True)
    r.to_csv(dest/'structure.csv')
    a=pd.DataFrame(confirm).groupby('phase').sum()
    a.to_csv(dest/'zju.csv')
    print(r.loc['run'][['n','streams','bad','opposite_rate','shifted_rate','odd','perfect_prefix','exact','peak','people_all_complete']].round(3).to_string())
    print(a.to_string())
if __name__=='__main__':run(Path(sys.argv[1]),list(map(Path,sys.argv[3:])),Path(sys.argv[2]))
