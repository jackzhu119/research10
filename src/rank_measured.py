"""S198. Audit frozen current and lagged scores using within-position ranks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from design_measured import released,mean_log,strategies,controls,describe,holm
from rank_evidence import midrank,score_path

def run_value(y,z,prior):
    m=len(y)//2
    pos=np.arange(len(y))%2
    forecasts=strategies(z,m)
    ranks=midrank(z,pos)
    warped=np.arcsinh(z)*np.where(pos,3.,.12)+np.where(pos,-5.,11.)
    np.testing.assert_array_equal(midrank(warped,pos),ranks)
    out={}
    for name,s in forecasts.items():
        d=score_path(y,s,prior)
        if name=='combined':
            for k in ['rank','minimum','fixed','nominal','quota']:np.testing.assert_array_equal(d[k],out['current'][k])
        if name=='clock':
            for k in ['minimum','fixed','nominal','quota']:np.testing.assert_array_equal(d[k],0.)
        if min(d['fixed']-d['minimum'])<-1.e-11:raise ArithmeticError
        out[name]=d
    return out

def run(folder,log,dest):
    for f in [dest,log]:f.mkdir(exist_ok=True,parents=True)
    prior=controls(20)['swap']
    a=[]
    for tag,y,z in released(folder):
        for name,d in run_value(y,z,prior).items():
            a.append(pd.DataFrame(dict(**tag,method=name,position=np.arange(1,41),**d)))
    a=pd.concat(a,ignore_index=True)
    assert len(a)==4*(518+263+144)*40
    a.to_csv(log/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    key=['study','method']
    cols=['minimum','fixed','nominal','quota']
    timing=a.groupby(key+['position','person'])[cols].mean().groupby(key+['position']).mean()
    timing['cost']=timing.fixed-timing.minimum
    timing.to_csv(dest/'timing.csv')
    x=a[a.position==40]
    m=x.groupby(key+['person'])[cols].mean()/40
    summary=m.groupby(key).mean().join(x.groupby(key).agg(runs=('person','size'),people=('person','nunique')))
    summary['log_arithmetic_e']=x.groupby(key+['person']).minimum.apply(mean_log).groupby(key).apply(mean_log)
    summary['cost_at_20']=timing.xs(20,level='position').cost
    summary.to_csv(dest/'summary.csv')
    (x.groupby(key+['role','person'])[cols].mean()/40).groupby(key+['role']).mean().to_csv(dest/'roles.csv')
    stats=pd.DataFrame([dict(study=g,method=h,**describe(v.minimum)) for (g,h),v in m.groupby(key) if h in ['current','lag']])
    for t in ['p','sign_p']:stats['holm_'+t]=holm(stats[t])
    stats.to_csv(dest/'effects.csv',index=False)
    print(summary.round(5).to_string())
    print(stats[['study','method','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(7).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
