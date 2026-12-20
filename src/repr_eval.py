"""S72. Joint calibration from other people's early exit times in run 2."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from repr_blocks import READERS,REPS,jobs,ROOT
from clock_exit import AGES,INIT,minimum,profile,models,pairs,routes
from exit_fast import fast,binary
from terminal_order import choices
from stats_common import describe,holm
from continuous_clock import signflip
OLD='mean_amplitude'
ORDER=['native','reverse']

def calibration(job):
    base,ds,p=job
    tables={};checks={}
    for b in READERS[ds](base,p):
        seen=b.key in tables
        score=[]
        for rep in REPS:
            a=b.project(rep,training=True)
            z=np.stack([fast(a.prior(reverse)) for reverse in [False,True]])
            if not seen and rep==OLD:
                err=max(abs(profile(a.prior(i==1))-z[i]).max() for i in [0,1])
                assert err<1.e-8,err
                checks[b.key]=err
            score.append(z)
        tables.setdefault(b.key,[]).append(np.stack(score,axis=1))
    return [(key,p,np.mean(q,axis=0),len(q),checks[key]) for key,q in tables.items()]

def best(mat):
    assert mat.shape[:2]==(6,2) and np.isfinite(mat).all()
    j=int(np.argmin(mat.min(axis=(1,2,3))))
    law,_=minimum(mat[j])
    return (REPS[j],*law),int(np.sum(mat==mat.min()))

def parameters(rows):
    laws={};perfold=[];summary=[];curves=[];check=[];fixed={}
    for group in sorted(set(a[0] for a in rows)):
        d=[a for a in rows if a[0]==group]
        ids=[a[1] for a in d];assert len(set(ids))==len(ids)
        tensor=np.stack([a[2] for a in d])
        dim=2 if group.endswith('_2D') else 1
        check.append(dict(key=group,people=len(ids),blocks=sum(a[3] for a in d),dual_checks=2*len(ids),
                         max_error=max(a[4] for a in d)))
        avg=tensor.mean(0)
        fixed[group]=best(avg[0])[0]
        for k,order in enumerate(ORDER):
            for j,name in enumerate(REPS):
                for v,init in enumerate(INIT):
                    for w,route in enumerate(routes(dim)):
                        cost=avg[k,j,v,w]
                        keep=cost==cost.min()
                        tag=dict(key=group,order=order,representation=name,init=init,route=route)
                        summary.append(dict(**tag,best_age=int(AGES[keep][0]),last_age=int(AGES[keep][-1]),ties=keep.sum(),
                            dispersion=cost.min(),overall=cost.min()==avg[k].min(),at250=cost[246],at750=cost[746]))
                        curves.append(pd.DataFrame({**tag,'age':AGES,'dispersion':cost}))
        for j,p in enumerate(ids):
            train=np.delete(tensor,j,axis=0).mean(0)
            fit={}
            restricted,ties=minimum(train[0,REPS.index(OLD)])
            for label,(law,nt) in [('joint',best(train[0])),('reverse',best(train[1])),('reference',((OLD,*restricted),ties))]:
                rep,init,route,m=law
                idx=(int(label=='reverse'),REPS.index(rep),INIT.index(init),routes(dim).index(route),m-4)
                perfold.append(dict(key=group,selection=label,representation=rep,init=init,route=route,age=m,
                               ties=nt,calibration=train[idx],excluded_person=tensor[(j,*idx)]))
                fit[label]=law
            for rep in REPS:fit[rep]=(rep,*fit['joint'][1:])
            laws[group,p]=fit
    fold=pd.DataFrame(perfold).groupby(['key','selection','representation','init','route','age']).agg(
        people=('ties','size'),max_ties=('ties','max'),calibration=('calibration','mean'),held=('excluded_person','mean')).reset_index()
    return laws,fixed,dict(minima=pd.DataFrame(summary),folds=fold,checks=pd.DataFrame(check),profiles=pd.concat(curves,ignore_index=True))

def predict(a,laws):
    ix,q=models(a,laws)
    early=(a.n[ix]<a.cap)&(a.n[ix]>a.missing)
    valid=a.n[ix]>25
    count=np.maximum(0,a.n[ix]-a.missing)
    z=np.stack([a.x[i].sum(0) for i in ix])
    # Only the first 1 s is used in a prefix, independent of final duration.
    onset=np.stack([a.x[i][:25-a.missing].sum(0) for i in ix])
    def decision(delta):
        if a.dim==2:return choices(delta)
        return .5+.5*np.sign(delta)*np.array([1.,-1.])
    forecasts={}
    for name,m in q.items():
        mu=m[...,0];sd=np.sqrt(m[...,1]-mu*mu)
        end=(z-count[:,None]*mu)/sd
        start=(onset-(25-a.missing)*mu)/sd
        dispersion=pairs(np.abs(end[early]).max(axis=1,keepdims=True))[0] if early.sum()>=2 else np.nan
        forecasts[name]=dispersion,decision(end),decision(start)
    return ix,valid,forecasts

def score(b,law,index):
    outputs={}
    for rep in sorted(set(v[0] for v in law.values())):
        a=b.project(rep)
        options={name:v[1:] for name,v in law.items() if v[0]==rep}
        ix,live,result=predict(a,options)
        outputs.update(result)
    # No use of actual edges before the full set of terminal and prefix decisions is available.
    u=b.actual[ix];cmd=b.command[ix]
    good=u>0;known=u!=0;error=good&(cmd!=u);prefix=live&good
    def credit(v):
        return 100*v[np.arange(len(u)),np.maximum(u-1,0)]
    for key,(cost,v,first) in outputs.items():
        z=credit(v);s=credit(first)
        yield dict(key=b.key,person=b.person,block=index,method=key,dispersion=cost,events=len(u),
                resolved=sum(good),arrivals=sum(known),short=sum(a.n[ix]<=a.missing),ties=sum((v>0).sum(1)>1),
                errors=sum(error),prefix_n=sum(prefix),credit=z[good].sum(),error_credit=z[error].sum(),
                prefix_credit=s[prefix].sum(),disagree=(v!=outputs['joint'][1]).any(axis=1).sum())

def test(job):
    base,ds,p,laws=job
    return [r for j,b in enumerate(READERS[ds](base,p)) for r in score(b,laws[b.key,p],j)]

def summarize(t):
    scores=[];tests=[]
    for group,d in t.groupby('key'):
        s=d.groupby(['person','method'])
        cnt=s[['events','resolved','arrivals','errors','prefix_n','credit','error_credit','prefix_credit','disagree','short','ties']].sum()
        cnt['agreement']=cnt.credit/cnt.resolved
        cnt['low']=cnt.credit/cnt.arrivals
        cnt['high']=cnt.low+100*(1-cnt.resolved/cnt.arrivals)
        cnt['on_errors']=cnt.error_credit/cnt.errors
        cnt['prefix']=cnt.prefix_credit/cnt.prefix_n
        cnt['dispersion']=s.dispersion.mean()
        for key,x in cnt.groupby('method'):
            q=d[d.method==key]
            scores.append(dict(key=group,method=key,people=len(x),blocks=len(q),unpaired=q.dispersion.isna().sum(),
              **{field:x[field].sum() for field in ['events','resolved','arrivals','errors','prefix_n','short','ties','disagree']},
              **{field:x[field].mean() for field in ['agreement','low','high','on_errors','prefix','dispersion']},
              minimum=x.agreement.min(),maximum=x.agreement.max(),error_people=x.on_errors.notna().sum()))
        for metric in ['agreement','dispersion','prefix','on_errors']:
            matrix=cnt[metric].unstack()
            for label in ['reference',OLD,'reverse']:
                x=((matrix.joint-matrix[label])*(-1 if metric=='dispersion' else 1)).dropna()
                z=describe(x)
                prob=signflip(x) if group.startswith('Wang') else z['p']
                if np.all(x==0):prob=1.
                tests.append(dict(key=group,metric=metric,base=label,primary=group.endswith('_LR') and label=='reference'
                          and metric in ('dispersion','agreement'),test_p=prob,**z))
    e=pd.DataFrame(tests)
    assert e.primary.sum()==8
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'test_p'])
    return dict(scores=pd.DataFrame(scores),tests=e)

def run(base,dest,n):
    binary()
    tasks=list(jobs(base))
    with ProcessPoolExecutor(max_workers=n) as pool:
        rows=[w for z in pool.map(calibration,tasks) for w in z]
        laws,fixed,out=parameters(rows)
        todo=[(*j,{k:v for k,v in laws.items() if k[0].startswith(j[1]+'_') and k[1]==j[2]}) for j in tasks]
        events=pd.DataFrame([r for a in pool.map(test,todo) for r in a])
    out.update(summarize(events))
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'discovery.json').write_text(json.dumps(fixed,indent=2,sort_keys=True)+'\n')
    for name,d in out.items():
        if name=='profiles':d.to_csv(dest/'profiles.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        else:d.to_csv(dest/(name+'.csv'),index=False)
    print(out['checks'].to_string(index=False))
    print(out['minima'].query("overall and order=='native'")[['key','representation','init','route','best_age','dispersion']].round(6).to_string(index=False))
    print(out['scores'].query("method=='joint'")[['key','unpaired','events','resolved','agreement','on_errors','prefix','dispersion']].round(5).to_string(index=False))
    print(out['tests'].query('primary')[['key','metric','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
