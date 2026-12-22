"""S186. Schedule statistics, held roles and participant-level means."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from transposition import controls,diagnostics
from path_reuse import inputs
from stats_common import describe

def run(folder,log,dest):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    laws=controls(20);k=np.arange(21)
    rules=[];distrib=pd.DataFrame(dict(k=k,**laws))
    for name,p in laws.items():
        rules.append(dict(model=name,accuracy=p@k/20,switch=p@((k/20)**2+(1-k/20)**2),
            count_var=p@((k-p@k)**2),KL_to_uniform=p@np.log(p/laws['uniform']),
            KL_to_tilt=p@np.log(p/laws['tilt'])))
    data=inputs(folder);observed=[];positions=[];effect=[];all_runs=[]
    for ds in ['Dreyer','Farabbi','Cho']:
        cases=data['run',ds,40]
        n_others=sum(len(v) for (scope,name,n),v in data.items() if name==ds and scope=='run' and n!=40)
        role=np.array([x[3] for x in cases]);person=np.array([x[0] for x in cases])
        y=np.stack([x[4] for x in cases])
        a,diag=diagnostics(y)
        v=pd.DataFrame(dict(study=ds,person=person,role=role,k=a,hit=a/20,
            switch=(y[:,1:]!=y[:,:-1]).mean(1),**{'log_'+name:np.log(p[a]) for name,p in laws.items()}))
        v['vs_uniform']=v.log_swap-v.log_uniform;v['vs_tilt']=v.log_swap-v.log_tilt
        all_runs.append(v)
        for tag in ['all',*np.unique(role)]:
            keep=role==tag if tag!='all' else np.ones(len(role),bool)
            c,z=diagnostics(y[keep])
            observed.append(dict(study=ds,role=tag,excluded_non40=n_others,
               **z,vs_uniform=v.vs_uniform[keep].mean(),vs_tilt=v.vs_tilt[keep].mean(),
               switch_resid=z['switch']-np.mean((c/20)**2+(1-c/20)**2)))
            positions.extend([dict(study=ds,role=tag,position=j+1,right=x) for j,x in enumerate((y[keep]>0).mean(0))])
        distrib[ds]=np.bincount(a,minlength=21)
        for col in ['hit','switch','vs_uniform','vs_tilt']:
            avg=v.groupby('person')[col].mean()
            target=rules[0][dict(hit='accuracy',switch='switch')[col]] if col in ['hit','switch'] else 0.
            effect.append(dict(study=ds,measure=col,reference=target,**describe(avg,null=target)))
    pd.concat(all_runs,ignore_index=True).to_csv(log/'schedules.csv',index=False)
    for name,rows in [('laws',rules),('observed',observed),('effect',effect),('counts',distrib),('position',positions)]:
        t=pd.DataFrame(rows);t.to_csv(dest/(name+'.csv'),index=False)
        if name=='laws':print(t.round(7).to_string(index=False))
        if name=='observed':print(t[t.role=='all'].round(6).to_string(index=False))
        if name=='effect':print(t[['study','measure','estimate','lo','hi']].round(6).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
