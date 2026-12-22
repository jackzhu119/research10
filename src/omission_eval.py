from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from address_effect_eval import streams
from omission import validate,assess
from reference_race import compiled
from stats_common import describe,holm

def unit(job):
    root,ds,p=job
    out=[]
    for idx,(task,axis,*v) in enumerate(streams(root,ds,p)):
        if task!='MI':continue
        key=ds+'-'+task+'-'+axis
        out.extend(dict(key=key,person=p,run=idx,**r) for r in assess(*v))
    return out

def summarize(t,ref,dest):
    k=['key','person','run','pair','phase']
    old=pd.read_csv(ref/'effects.csv')
    old=old[(old.slot=='second')&(old.primary==1)]
    joint=t.merge(old[k+['location']],on=k,validate='one_to_one')
    assert len(t)==len(joint)==len(old)
    np.testing.assert_allclose(joint.relative,joint.location,atol=1e-9,rtol=1e-10)
    for keys,fn in [(['key'],'summary'),(['key','phase'],'age')]:
        q=t.groupby(keys+['person'])[list(t.columns[5:])].mean()
        s=q.groupby(keys).mean().join(t.groupby(keys).agg(people=('person','nunique'),trials=('person','size')))
        s.to_csv(dest/(fn+'.csv'))
        if fn=='summary':print(s.round(5).to_string())
    e=[]
    for key,z in t.groupby('key'):
        for a in ['R','F']:
            x=z.groupby('person')[a]
            e.append(dict(key=key,update=a,median_trial=float(x.median().mean()),**describe(x.mean())))
    e=pd.DataFrame(e);e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    print(e[['key','update','estimate','lo','hi','median_trial','positive','holm','sign_holm']].round(6).to_string(index=False))

def run(root,log,dest,workers):
    compiled();dest.mkdir(exist_ok=True,parents=True)
    test=validate()
    pd.DataFrame([test]).to_csv(dest/'exact.csv',index=False)
    print(test,flush=True)
    jobs=[(root/'restore',ds,p) for ds,n in [('Stieger',62),('Shin',10),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame([r for rows in pool.map(unit,jobs) for r in rows])
    log.mkdir(exist_ok=True,parents=True)
    t.to_csv(log/'updates.csv',index=False)
    summarize(t,root/'s174',dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
