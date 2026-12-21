from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from fixed_observation import exercise,physio
from stats_common import describe,holm

def unit(job):
    base,p,task=job
    x=physio(base,p,task)[:36]
    assert x.shape==(36,100)
    m,d=exercise(x,750,16,np.random.default_rng([130,p,int(task=='ME')]))
    k=dict(person=p,task=task)
    return dict(**k,**m),[dict(**k,**r) for r in d]

def summaries(a,t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    s=a.drop(columns=['person','relative_error']).groupby('task').sum()
    s['relative_error']=a.groupby('task').relative_error.max()
    print(s.to_string());s.to_csv(dest/'sensitivity.csv')
    g=t.groupby(['task','method'])
    f=g.agg(people=('person','nunique'),assignments=('person','size'),mean_compatible=('assignments','mean'),
       mean_forced=('forced','mean'),unique=('unique','sum'),excluded=('excluded','sum'),
       uncertainty=('uncertainty','mean'),recovered=('recovered','mean'))
    print(f.round(5).to_string());f.to_csv(dest/'recovery.csv')
    test=[]
    z=t.groupby(['task','person','method']).recovered.mean().unstack()
    for task,v in z.groupby(level=0):
        test.append(dict(task=task,**describe(v.prefix-v.one)))
    w=pd.DataFrame(test);w['holm']=holm(w.p);w['holm_sign']=holm(w.sign_p)
    w.to_csv(dest/'contrast.csv',index=False)
    print(w[['task','n','estimate','lo','hi','positive','holm','holm_sign']].round(5).to_string(index=False))
    assert not t.excluded.sum()

def run(base,tmp,dest,workers):
    jobs=[(base,p,task) for p in range(1,110) for task in ['MI','ME']]
    with ProcessPoolExecutor(workers) as pool:
        m,t=zip(*pool.map(unit,jobs),strict=True)
    a=pd.DataFrame(m);d=pd.DataFrame([q for l in t for q in l])
    tmp.mkdir(exist_ok=True,parents=True)
    a.to_csv(tmp/'sensitivity.csv',index=False)
    d.to_csv(tmp/'recovery.csv.gz',index=False)
    summaries(a,d,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
