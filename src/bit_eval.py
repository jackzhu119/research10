"""S121. Three binary partitions controlling for the number of label bits supplied."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from marginal_eval import first_units,reference,blocks,bounds
from marginal_reference import Marginal,normalize,raw
from bit_reference import bit,online,PARTITIONS
from contact_fast import native,batch
from stats_common import describe,holm

def assess(z):
    ref=reference(z)
    x=z.packets;n=np.array(list(map(len,x)))
    v=np.concatenate(x);f=v[np.r_[0,n.cumsum()[:-1]]]
    k=np.arange(len(n))
    current=first_units(f,ref)
    blind=Marginal(4,750,z.initial)
    uncond=[];imbalanced=[];starts=[]
    for j,q in enumerate(x):
        uncond.append(blind.moments())
        if j%4==0:starts=[]
        starts.append(z.prompt[j])
        if j%4==3:imbalanced.append(int(len(set(starts))!=4))
        blind.consume(q)
    uncond=np.stack(uncond)
    params,singular=normalize(uncond,z.initial)
    choices={'none':(params,uncond,np.zeros(len(n),bool),singular)}
    for key in (*PARTITIONS,'pool'):
        observed=bit('axis' if key=='pool' else key,z.prompt)
        choices[key]=online(z.route,750,z.initial,key,x,observed)
    truth=raw(ref[4]);balanced=not imbalanced[0];out=[];proof=[]
    for label,(a,m,sub,bad) in choices.items():
        if label in PARTITIONS and balanced:
            target=truth if label=='axis' else uncond[4]
            err=abs(m[4]-target)/np.maximum(abs(target),1.)
            np.testing.assert_allclose(m[4],target,rtol=1.e-11,atol=1.e-11)
            proof.append(dict(dataset=z.dataset,route=z.route,partition=label,max_err=err.max()))
        phi=np.repeat(a,n,axis=0)
        pred=batch((v-phi[:,:,0])/phi[:,:,1],n,feedback=1.5)
        coord=first_units(f,a)
        val=bounds(pred,z.edge,z.prompt,n)
        val.update(events=np.ones(len(n),int),fallback=sub,singular=bad.sum(1),
              first_mae=abs(current-coord).mean(1),integer_match=(np.floor(current)==np.floor(coord)).all(1))
        for stage,mask in [('anchor',k==4),('later',k>4),('main',k>=4)]:
            out.append(dict(**z.fields(),partition=label,stage=stage,**{l:r[mask].sum() for l,r in val.items()}))
    return out,proof,dict(**z.fields(),packets=len(imbalanced),unbalanced=sum(imbalanced),first_bad=imbalanced[0],tail=len(n)%4)

def unit(job):return [assess(b.first()) for b in blocks(*job) if b.axis=='2D']
def summarize(t,dest):
    keys=['dataset','partition','stage'];fields=list(t.columns[t.columns.get_loc('stage')+1:])
    q=t.groupby(keys);s=q[fields].sum().join(q.person.nunique().rename('people')).join(q.size().rename('runs'))
    u=t.groupby(keys+['person'])[fields].sum()
    for k in fields:
        if k!='events':s['mean_'+k]=(u[k]/u.events).groupby(level=keys).mean()
    s.to_csv(dest/'estimates.csv')
    print(s.reset_index().query("stage=='main'")[['dataset','partition','events','fallback','singular','mean_first_mae','mean_integer_match',
        'mean_joint','mean_unknown','mean_hit_lower','mean_hit_upper','mean_factual_hit']].round(4).to_string(index=False))
    contrast=[]
    for (ds,st),g in t.query("stage!='anchor'").groupby(['dataset','stage']):
        p=g.groupby(['person','partition'])[['first_mae','events']].sum()
        a=(p.first_mae/p.events).unstack()
        for other in ('none','sign','diagonal','pool'):
            contrast.append(dict(dataset=ds,stage=st,other=other,**describe(a[other]-a['axis'])))
    e=pd.DataFrame(contrast)
    main=e.stage=='main'
    e.loc[main,'holm']=holm(e.loc[main,'p'])
    e.loc[main,'holm_sign']=holm(e.loc[main,'sign_p'])
    e.to_csv(dest/'primary.csv',index=False)
    print(e[main][['dataset','other','estimate','lo','hi','positive','holm','holm_sign']].round(6).to_string(index=False))

def run(stg,fer,tmp,dest,workers):
    native()
    j=[(stg,fer,ds,p) for ds,n in [('Stieger',62),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:
        result=[z for part in pool.map(unit,j) for z in part]
    assert len(result)==1196+375
    t=pd.DataFrame([z for a,_,_ in result for z in a])
    v=pd.DataFrame([z for _,a,_ in result for z in a])
    w=pd.DataFrame([q for _,_,q in result])
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'bits.csv.gz',index=False)
    w.to_csv(tmp/'schedule_bits.csv.gz',index=False)
    audit=w.groupby(['dataset','task']).agg(runs=('person','size'),packets=('packets','sum'),unbalanced=('unbalanced','sum'),
        first_bad=('first_bad','sum'),tail=('tail','sum'))
    check=v.groupby(['dataset','route','partition']).agg(evaluated=('max_err','size'),max_error=('max_err','max'))
    audit.to_csv(dest/'schedule.csv');check.to_csv(dest/'identity.csv')
    print(audit.to_string());print(check.to_string())
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
