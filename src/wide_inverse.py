"""S47. Shared-memory 62-dimensional optimization and sensor specificity assay."""
from pathlib import Path
import sys,gc
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from wide_data import plans,streams,materialize,template,OTHER,SMALL,SIX,sub,LABELS,ROOT
from inverse_projection import unit,project,orient,cosines,score,agree,Objective
from stats_common import describe,holm

def optimize(obj,job):
    j,w=job
    fit=minimize(obj,w.ravel(),jac=True,method='L-BFGS-B',
           options=dict(maxiter=200,maxls=50,ftol=1e-13,gtol=1e-9))
    assert np.isfinite(fit.fun)
    row=dict(start=j,objective=fit.fun,steps=fit.nit,evaluations=fit.nfev,success=bool(fit.success),
             max_gradient=abs(fit.jac).max(),message=str(fit.message))
    return row,obj.original(fit.x)

def estimation(data,request,seed,threads,starts=24):
    obj=Objective(data)
    rng=np.random.default_rng(seed)
    prior=unit(rng.normal(size=(starts,2,obj.d)))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        output=list(pool.map(partial(optimize,obj),enumerate(prior)))
    winner=min(range(len(output)),key=lambda j:output[j][0]['objective'])
    record,w=output[winner]
    assert np.isclose(record['objective'],score(data,w),atol=1e-10)
    names,choices=orient(project(data,w),request,data.early)
    return w,names,[dict(**a,selected=i==winner) for i,(a,_) in enumerate(output)]

def load_previous(key,ref):
    table=pd.read_csv(ROOT/'results/S42/weights.csv')
    z=table[(table.dataset==key['dataset'])&(table.task==key['task'])&(table.split==key['split'])&(table.fit==ref)].sort_values('axis')
    assert len(z)==2 and all(z.axis==z.source_axis)
    w=np.zeros((2,62));w[:,SMALL]=z[SIX].values
    return w,[np.eye(2)]

def localize(w,T,template):
    names=[];coeffs=[]
    for index,t in enumerate(T):
        for j,vec in enumerate(t.T@w):
            target=unit(template)[j]
            pos=np.where(target!=0)[0]
            strongest=np.argsort(-abs(vec),kind='stable')[:min(len(pos),int((vec!=0).sum()))]
            shared=len(set(pos)&set(strongest))
            literal=target.copy()
            if j==0 and len(pos)==4:literal[SMALL[2:4]]*=-1
            names.append(dict(orientation=index,axis='xy'[j],signed_cos=vec@target,literal_cos=vec@literal,
                    supported=len(pos),recovered=shared,energy=sum(vec[pos]**2),top=' '.join(LABELS[q] for q in strongest)))
            coeffs.append(dict(orientation=index,axis='xy'[j],source_axis='xy'[abs(t[:,j]).argmax()],
                               **dict(zip(LABELS,vec))))
    return names,coeffs

def report(key,cal,test,models,ref):
    actual=test.actual;req=test.request
    recorded=actual>0;incorrect=recorded&(actual!=req)
    results=[];observations=[];details=[];stats=[];vectors=[]
    truth=template(key['task'])
    rotation=np.linalg.qr(np.random.default_rng(47177).normal(size=(62,62)))[0]
    for name,(w,naming) in models.items():
        z=project(test.design,w)
        q=cosines(w,truth)
        m,t=localize(w,naming,truth)
        vectors.extend([dict(**key,model=name,**x) for x in t])
        details.extend([dict(**key,model=name,**x) for x in m])
        # Rotation invariance on a block chosen independently of outcome and performance.
        case=cal.design.subset(cal.design.block==0)
        np.testing.assert_allclose(project(case,w),project(case.transform(rotation),w@rotation),atol=1e-8,rtol=1e-9)
        values=np.linalg.eigvalsh(cal.design.cov[cal.design.early].mean((0,1)))
        results.append(dict(**key,model=name,ref=ref,ties=len(naming),people=len(set(test.person)),
                         calibration=len(cal.request),early=sum(cal.design.early),test=len(actual),reached=recorded.sum(),
                         mistakes=incorrect.sum(),cosine=q.mean(),cosine_worse=q.min(),condition=values[-1]/values[0],
                         fit_cost=score(cal.design,w),test_cost=score(test.design,w)))
        observations.append((name,agree(z,actual,naming)*100,agree(z,req,naming)*100))
    for metric,index,mask in [('reached',1,recorded),('mistakes',1,incorrect),('goal_on_miss',2,incorrect),('goal',2,req>0)]:
        g=pd.DataFrame({q[0]:q[index][mask] for q in observations}).groupby(test.person[mask]).mean()
        for comp in ['Omitted','Six']:
            main=key['split']=='primary' and metric=='reached' and comp=='Omitted'
            stats.append(dict(**key,metric=metric,base=comp,model='Wide',primary=main,
               base_mean=g[comp].mean(),wide_mean=g.Wide.mean(),**describe(g.Wide-g[comp])))
    return results,details,stats,vectors

def run(base,dest,threads):
    dest.mkdir(exist_ok=True,parents=True)
    storage=[[],[],[],[]];restarts=[]
    for key,tr,te,ref,seed in plans():
        cal=materialize(streams(base,key,tr),2,ref)
        models={}
        for label,cols in [('Wide',np.arange(62)),('Omitted',OTHER)]:
            d=cal.design if label=='Wide' else sub(cal.design,cols)
            w,t,info=estimation(d,cal.request,seed,threads)
            vec=np.zeros((2,62));vec[:,cols]=w
            models[label]=(vec,t)
            restarts.extend([dict(**key,model=label,**row) for row in info])
            del d;gc.collect()
        test=materialize(streams(base,key,te),3,ref)
        models['Six']=load_previous(key,ref)
        for s,v in zip(storage,report(key,cal,test,models,ref),strict=True):s.extend(v)
        del cal,test
        gc.collect()
        print(key['dataset'],key['task'],key['split'],'complete',flush=True)
    fit,loc,c,w=map(pd.DataFrame,storage)
    assert c.primary.sum()==6
    c.loc[c.primary,'holm']=holm(c.loc[c.primary,'p'])
    for f,df in [('fits',fit),('localization',loc),('contrasts',c),('weights',w),('restarts',pd.DataFrame(restarts))]:
        df.to_csv(dest/(f+'.csv'),index=False)
    print(c[c.primary][['dataset','task','base_mean','wide_mean','estimate','lo','hi','holm']].round(4).to_string(index=False))
    print(loc[(loc.split=='primary')&(loc.model=='Wide')][['dataset','task','axis','signed_cos','energy','top']].round(4).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
