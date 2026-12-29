"""S607. Actual consecutive choices, controlling for run ends and intervening cues."""
import numpy as np
import pandas as pd
from rest_ready import verify,DEST,BASE,ROOT,tab,PRIMARY
from ready_score import person
from rest_compare import assess,holm,read
from adjacency_source import transitions

OUT=BASE/'s607score'
METRICS=['both','one','neither','ba_pair','gap','cov','square','dispersion','earned','lost',
         'correct','independent','same_count','moved','first','second','trials_ba']
STEPS=[('wide','zero'),('keep','seven_zero'),('quiet','spline'),('quiet','refit'),('quiet','keep')]


def summarize(y,a,b,ix,opposite):
    """One record and strategy, average the 7 known sites only after per-site metrics."""
    n=ix.sum()
    if n==0:raise ValueError('No eligible consecutive cues')
    left=y[ix.nonzero()[0]]==0
    hits=a==y
    v=hits[:,1:][:,ix]
    w=hits[:,:-1][:,ix]
    changed=(a!=b)
    ref=(b==y)
    prev=ref[:,:-1][:,ix]&ref[:,1:][:,ix]
    cur=w&v
    m1,m2=w.mean(1),v.mean(1)
    if opposite:
        f=np.where(left,w,v)
        g=np.where(left,v,w)
        np.testing.assert_array_equal(cur,f&g)
    else:f,g=w,v
    u=f.mean(1);t=g.mean(1)
    both=cur.mean(1)
    square=((u+t)/2)**2
    disp=((u-t)/2)**2
    cv=both-u*t
    np.testing.assert_allclose(both,square-disp+cv,atol=1.e-14,rtol=0)
    l=hits[:,y==0].mean(1);r=hits[:,y==1].mean(1)
    metrics=dict(both=both,one=(w^v).mean(1),neither=(~w&~v).mean(1),ba_pair=(u+t)/2,
                 gap=abs(u-t),cov=cv,square=square,dispersion=disp,earned=(cur&~prev).mean(1),
                 lost=(~cur&prev).mean(1),correct=hits.mean(1),independent=l*r,
                 same_count=(hits==ref).mean(1),moved=changed.mean(1),first=m1,second=m2,trials_ba=(l+r)/2)
    assert set(metrics)==set(METRICS)
    np.testing.assert_allclose(both-prev.mean(1),metrics['earned']-metrics['lost'],atol=1.e-14)
    return {k:float(v.mean())for k,v in metrics.items()}


def one(name,k):
    ds,i=person(k,name)
    y,_=read(k)
    can,run,kind,dt=transitions(k,y)
    switch=y[1:]!=y[:-1]
    with np.load(DEST/(k+'.npz'))as z:p={m:np.atleast_2d(z[m])>0 for m in z.files}
    masks=dict(all=can,opposite=can&switch,same=can&~switch)
    if ds.startswith('Dreyer'):
        masks.update(feedback=can&switch&(run[:-1]>=3))
    meta=dict(dataset=ds,i=i,record=k,kind=kind,trials=len(y),delta=dt)
    res=[]
    for part,sl in masks.items():
        meta[part]=int(sl.sum())
        if not sl.any():continue
        for m,ref in STEPS:
            a,b=np.broadcast_arrays(p[m],p[ref])
            op=part in ('opposite','feedback')
            old=summarize(y,b,b,sl,op)
            new=summarize(y,a,b,sl,op)
            assert abs(new['both']-old['both']-(new['earned']-new['lost']))<1.e-13
            res.append(dict(dataset=ds,i=i,record=k,part=part,method=m,reference=ref,eligible=int(sl.sum()),
                 **{f'old_{h}':old[h]for h in METRICS},**new))
    return meta,res


def run():
    OUT.mkdir(exist_ok=True)
    z=[one(name,k)for name,keys in verify()for k in keys]
    meta=pd.DataFrame([m for m,_ in z])
    r=pd.DataFrame([q for _,v in z for q in v])
    meta.to_csv(OUT/'records.csv',index=False)
    r.to_csv(OUT/'transitions.csv',index=False)
    assert (meta['all']==meta.opposite+meta.same).all()
    assert len(meta)==369
    tab(607,'population',meta.groupby(['dataset','kind']).agg(n=('i','nunique'),recordings=('record','count'),
                 trials=('trials','sum'),adjacent=('all','sum'),opposite=('opposite','sum'),same=('same','sum'),
                 feedback_opposite=('feedback','sum'),clock_min=('delta','min'),clock_max=('delta','max')).reset_index())
    f=METRICS+['old_'+x for x in METRICS]
    r=r.groupby(['dataset','i','part','method','reference'],as_index=False)[f].mean()
    levels=[];tests=[]
    for (name,part,m,ref),v in r.groupby(['dataset','part','method','reference']):
        info=dict(dataset=name,part=part,method=m,reference=ref)
        levels.append(dict(**info,n=len(v),**v[f].mean().to_dict()))
        stats=['both','one','neither','ba_pair','square','dispersion','cov','gap','independent','trials_ba']
        for field in stats:
            tests.append(dict(**info,metric=field,**assess(v[field].values-v['old_'+field].values,607)))
    a=pd.DataFrame(tests)
    q=a[(a.method=='wide')&(a.part=='opposite')&(a.metric=='both')&a.dataset.isin(PRIMARY)].copy()
    assert len(q)==3
    q['holm']=holm(q.p_sign.values)
    tab(607,'levels',levels);tab(607,'effects',a);tab(607,'primary',q)
    print(q[['dataset','mean','lo','hi','better','worse','tied','holm']].round(5).to_string(index=False))


if __name__=='__main__':run()
