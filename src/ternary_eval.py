"""S48. Test physical signed sparsity independently of sensor identity."""
from pathlib import Path
import gc,sys
import numpy as np
import pandas as pd
from inverse_projection import unit,orient,score,project,agree,cosines
from inverse_simulation import generate
from ternary import solve,continuous
from wide_data import materialize,plans,streams,template,ROOT,LABELS
from wide_inverse import localize,load_previous
from stats_common import describe,holm

def fit(data,cmd,jobs):
    w,log=solve(data,jobs)
    models=dict(Signed=unit(w))
    diagnostics=[]
    for key,bit in [('Support',True),('Dense',False)]:
        models[key],d=continuous(data,w,bit)
        diagnostics.append(dict(model=key,**d))
    transforms={}
    for name,vec in models.items():
        transforms[name]=orient(project(data,vec),cmd,data.early)[0]
    return models,transforms,log,diagnostics

def existing(key):
    tab=pd.read_csv(ROOT/'results/S47/weights.csv')
    keep=tab[(tab.split==key['split'])&(tab.dataset==key['dataset'])&(tab.task==key['task'])&(tab.model=='Wide')]
    w=None;names=[]
    for _,r in keep.groupby('orientation'):
        r=r.sort_values('axis')
        order=np.argsort(r.source_axis.values)
        raw=r[LABELS].values[order]
        if w is None:w=raw
        sign=np.sign((w*raw).sum(1))
        np.testing.assert_allclose(raw,sign[:,None]*w,atol=1e-12)
        names.append(sign[:,None]*np.eye(2)[order])
    return w,names

def simulated(jobs):
    records=[]
    for index in range(24):
        true,cmd,cases=generate(410000+index,index%2==0)
        d=cases['stepped'];mask=d.block<20
        training=d.subset(mask);test=d.subset(~mask)
        weights,trans,_,_=fit(training,cmd[mask],jobs)
        y=project(test,true)
        from inverse_projection import edges
        for name,w in weights.items():
            v=project(test,w)
            records.append(dict(problem=index,reference='common' if index%2==0 else 'own',model=name,
                           cosine=cosines(w,true).mean(),unobserved=score(test,w),
                           accuracy=100*agree(v,edges(y),trans[name])[test.early].mean()))
    return records

def evaluate(key,cal,test,models,names):
    expected=template(key['task'])
    present=test.actual>0
    wrong=present&(test.actual!=test.request)
    scores=[];location=[];coefs=[];performance={}
    for method,w in models.items():
        transforms=names[method]
        z=project(test.design,w)
        y=agree(z,test.actual,transforms)
        goal=agree(z,test.request,transforms)
        performance[method]=(y,goal)
        scores.append(dict(**key,method=method,ties=len(transforms),cosine=cosines(w,expected).mean(),
                    calibration_cost=score(cal.design,w),test_cost=score(test.design,w),n=len(np.unique(test.person)),
                    reached=sum(present),mistakes=sum(wrong),calibration_early=sum(cal.design.early)))
        loc,weights=localize(w,transforms,expected)
        for r,v in zip(loc,weights):
            a=int(r['axis']=='y')
            true=expected[a];vec=np.array([v[x] for x in LABELS])
            location.append(dict(**key,method=method,**r,nonzero=int(sum(vec!=0)),
                             signed_match=np.array_equal(np.sign(vec),np.sign(true))))
            coefs.append(dict(**key,method=method,**v))
    effects=[]
    for metric,k,mask in [('reached',0,present),('mistakes',0,wrong),('goal_on_miss',1,wrong),('goal',1,np.ones(len(present),bool))]:
        table=pd.DataFrame({name:z[k][mask]*100 for name,z in performance.items()}).groupby(test.person[mask]).mean()
        for name,a in table.items():
            if name=='Signed':continue
            delta=table.Signed-a
            main=key['split']=='primary' and metric=='reached' and name=='Wide'
            effects.append(dict(**key,metric=metric,model='Signed',base=name,primary=main,
                signed_mean=table.Signed.mean(),base_mean=a.mean(),**describe(delta)))
    return scores,location,coefs,effects

def run(base,dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    traces=[];optim=[];metrics=[[],[],[],[]]
    sim=simulated(jobs)
    for key,tr,te,ref,_ in plans():
        cal=materialize(streams(base,key,tr),2,ref)
        models,names,moves,status=fit(cal.design,cal.request,jobs)
        traces.extend([dict(**key,**a) for a in moves]);optim.extend([dict(**key,**a) for a in status])
        models['Wide'],names['Wide']=existing(key)
        models['Six'],names['Six']=load_previous(key,ref)
        test=materialize(streams(base,key,te),3,ref)
        for groups,data in zip(metrics,evaluate(key,cal,test,models,names),strict=True):groups.extend(data)
        del test,cal
        gc.collect()
        print(key['dataset'],key['task'],key['split'],'complete',flush=True)
    summary,loc,vec,effect=map(pd.DataFrame,metrics)
    assert effect.primary.sum()==6
    effect.loc[effect.primary,'holm']=holm(effect.loc[effect.primary,'p'])
    old=pd.read_csv(ROOT/'results/S47/contrasts.csv').query('metric=="reached" and base=="Six"')
    for name,prior in [('Wide','wide_mean'),('Six','base_mean')]:
        keep=effect.query('metric=="reached" and base==@name')
        m=keep.merge(old,on=['dataset','split','task'],validate='one_to_one',suffixes=('_new','_old'))
        np.testing.assert_allclose(m.base_mean_new,m['base_mean_old' if prior=='base_mean' else prior],atol=1e-8)
    for name,table in [('traces',traces),('refinement',optim),('fits',summary),('localization',loc),('weights',vec),('comparisons',effect),('dense_controls',sim)]:
        pd.DataFrame(table).to_csv(dest/(name+'.csv'),index=False)
    print(effect[effect.primary][['dataset','task','signed_mean','base_mean','estimate','lo','hi','holm']].round(5).to_string(index=False))
    print(loc[loc.method=='Signed'][['dataset','task','split','axis','signed_cos','signed_match','nonzero','top']].round(4).to_string(index=False))
    print(pd.DataFrame(sim).groupby('model')[['cosine','accuracy']].mean())

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
