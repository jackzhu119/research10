"""S125. Prospective-state calculation and support-stratified decomposition."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from prompt_path_eval import cases,labels
from mature_reference import policy
from memory_terms import moments,displacement,STATES,TERMS
from shin_validation import jobs
from transfer_audit import extract
from stats_common import describe,holm

def evaluate(tags,packets,y,initial,route,L,slope,omit=0):
    rows=[]
    g,bad=policy(packets,np.ones_like(y),(y-1)//2,initial,route,L,'marginal')
    x=np.stack([r[0] for r in packets])
    for j,k in enumerate(route):
        b,p,t,state,active,c,swap,err=moments(packets,y,j,'HV'.index(k),L,initial[j])
        pool,loss,signed,absolute,res=displacement(x[:,j],slope,b,p,t,g[:,j])
        for i,name in enumerate(STATES):
            for excl in (0,2):
                q=(state==i)&(np.arange(len(y))>=omit)&(active>excl if excl else True)
                if not q.any():continue
                rows.append(dict(**tags,coordinate=j,support=name,omit_active=excl,
                  events=q.sum(),zero=(pool[q]==0).sum(),fallback=bad[q,j].sum(),
                  same_history=(c[q]==0).sum() if i==4 else 0,exchange=c[q].sum(),
                  pool=pool[q].sum(),marginal=loss[q].sum(),
                  **dict(zip(TERMS,signed[q].sum(0),strict=True)),
                  **dict(zip(('abs_'+k for k in TERMS),absolute[q].sum(0),strict=True)),
                  residual=res[q].max(),swap_check=swap,moment_check=err))
    return rows

def unit(job):
    base,stg,fer,path,ds,p=job
    out=[];count=0
    if ds=='Shin':
        seen=set()
        for src in jobs(path,[p]):
            if src[3] in seen:continue
            seen.add(src[3])
            _,key,_,d,x,L,T,start,_=extract(src)
            if start[1]:continue
            out.extend(evaluate(dict(dataset=ds,axis='LR',person=p),[a[:,None] for a in x],d.command,
                 np.array([[0.,1.]]),'H',L,2047.5*.128/T,2))
            count+=1
    else:
        for b in cases(base,stg,fer,ds,p):
            out.extend(evaluate(labels(b),b.active.x,b.active.command,b.initial,b.route,750,54.6))
            count+=1
    return out,count

def summarize(t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    keys=['dataset','axis','coordinate','support','omit_active']
    collect=list(t.columns[t.columns.get_loc('events'):t.columns.get_loc('residual')])
    maxima=['residual','swap_check','moment_check']
    print(t[maxima].max())
    for k,v in [('coordinates',keys),('population',['dataset','support','omit_active'])]:
        g=t.groupby(v)
        r=g[collect].sum().join(g[maxima].max())
        r['people']=g.person.nunique()
        r['fraction']=(r.pool-r.marginal)/r.pool.replace(0,np.nan)
        r['challenge']=r.pool/r.events
        r.to_csv(dest/(k+'.csv'))
        if k=='population':
            print(r.reset_index().query("omit_active==0")[['dataset','support','events','zero','fallback',
              'exchange','challenge','fraction','retain','imbalance','pending']].round(5).to_string(index=False))
    results=[]
    for (ds,skip),v in t.groupby(['dataset','omit_active']):
        a=v.groupby(['person','support'])[['pool','marginal','events']].sum()
        f=((a.pool-a.marginal)/a.pool.replace(0,np.nan)).unstack().reindex(columns=['early','mature'])
        s=f.dropna()
        row=dict(dataset=ds,omit_active=skip,primary=ds!='Kim_practice' and skip==0,
          enrolled=len(f),early_valid=f.early.count(),mature_valid=f.mature.count(),
          early=s.early.mean(),mature=s.mature.mean(),n=len(s))
        if len(s)>1:row.update(describe(s.early-s.mature))
        results.append(row)
    z=pd.DataFrame(results)
    test=z.primary;assert test.sum()==4
    z.loc[test,'holm']=holm(z[test].p)
    z.loc[test,'holm_sign']=holm(z[test].sign_p)
    z.to_csv(dest/'contrast.csv',index=False)
    print(z[['dataset','omit_active','n','early','mature','estimate','lo','hi','positive','holm','holm_sign']].round(6).to_string(index=False))

def run(base,stg,fer,folder,tmp,dest,workers):
    path=next(folder.glob('*.zip'))
    a=[(base,stg,fer,path,ds,p) for ds,n in [('Stieger',62),('Forenzo',25),('Kim',37),('Shin',10)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:
        data,count=zip(*pool.map(unit,a),strict=True)
    assert sum(count)==3588+475+280+83
    t=pd.DataFrame([row for block in data for row in block])
    tmp.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'terms.csv.gz',index=False)
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
