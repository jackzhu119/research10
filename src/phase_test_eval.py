from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from phase_test import evaluate
from address_effect_eval import streams
from reference_race import compiled
from stats_common import describe,holm

def unit(job):
    root,ds,p=job
    out=[]
    for idx,(task,axis,*v) in enumerate(streams(root,ds,p)):
        if task!='MI':continue
        key=ds+'-'+task+'-'+axis
        out.extend(dict(key=key,person=p,run=idx,**r) for r in evaluate(*v))
    return out

def summarize(t,dest):
    fields=['violation','absolute','correct','preference','joint','early','hit','possible']
    keys=['key','method']
    dest.mkdir(exist_ok=True,parents=True)
    assert len(t)==2*8*(13156*2+907+550*2)
    c=t.groupby(keys+['person'])[fields].mean()
    q=c.groupby(keys).mean()
    q.to_csv(dest/'summary.csv')
    v=t.groupby(keys+['slot','person'])[fields].mean().groupby(keys+['slot']).mean()
    v.to_csv(dest/'slots.csv')
    rows=[];checks=[]
    for k,a in c.groupby(level=0):
        s=a.unstack('method')
        for field,base in [('absolute','native'),('absolute','marginal'),('correct','marginal')]:
            vals=s[field]
            d=vals.proposed-vals[base]
            if field=='absolute':d=-2*d/(vals[base]+vals.proposed)
            rows.append(dict(key=k,field=field,against=base,**describe(d)))
        for ref in ['hold_pool','hold_marginal','separate','uniform']:
            for name in ['absolute','correct']:
                vals=s[name]
                delta=vals.proposed-vals[ref]
                checks.append(dict(key=k,against=ref,field=name,mean=delta.mean(),mean_abs=abs(delta).mean(),
                       median=delta.median(),tied=int((abs(delta)<1e-12).sum())))
    e=pd.DataFrame(rows);e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    pd.DataFrame(checks).to_csv(dest/'ablation.csv',index=False)
    print(e[['key','field','against','estimate','lo','hi','positive','holm','sign_holm']].round(6).to_string(index=False))
    for ds in q.index.levels[0]:
        print(ds,q.loc[ds].loc[['native','marginal','proposed','hold_marginal'],['correct','preference']].round(4).values.tolist())

def run(root,log,dest,workers):
    compiled()
    jobs=[(root/'restore',ds,p) for ds,n in [('Stieger',62),('Shin',10),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame([r for rows in pool.map(unit,jobs) for r in rows])
    log.mkdir(exist_ok=True,parents=True)
    t.to_csv(log/'estimates.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summarize(t,dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
