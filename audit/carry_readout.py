"""S630. Matched-current vs own last visit's rest-only calibration."""
import numpy as np,pandas as pd
from carry_visit import checked,keys,GROUP,BASE,tab
from pair_matching import inputs
from rest_compare import assess,holm

FOLDER=BASE/'s630score'
METRICS='opposite same all ba left right lower'.split()


def success(y,masks,x,a):
    correct=(x>a[:,None])==y
    two=correct[:,:-1]&correct[:,1:]
    v={part:two[:,sl].mean()for part,sl in masks.items()}
    l=correct[:,y==0].mean(1);r=correct[:,y==1].mean(1)
    return dict(**v,ba=(l+r).mean()/2,left=l.mean(),right=r.mean(),lower=np.minimum(l,r).mean())


def run():
    FOLDER.mkdir(exist_ok=True)
    shifts=checked()
    metrics=[]
    for day,roster in enumerate(keys(),1):
        for i,key in enumerate(roster):
            y,masks,v=inputs(key)
            for phase in ['early','proximal']:
                for h in GROUP:
                    base,ready,_=v[h]
                    this=shifts[f'{phase}_{day}_{h}']
                    that=shifts[f'{phase}_{3-day}_{h}']
                    assert this.shape==that.shape==(53,len(base))
                    change=this-that
                    if phase=='proximal':np.testing.assert_allclose(
                        ready,base-this[i,:,None],atol=1.e-9)
                    other=that[i]+(change.sum(0)-change[i])/52.
                    offsets={'current':this[i],'alternate':that[i],'zero':this[i]*0,'alternate_drift':other}
                    for label,s in offsets.items():
                        metrics.append(dict(head=h,phase=phase,method=label,i=i,day=day,
                                            **success(y,masks,base,s)))
    t=pd.DataFrame(metrics);t.to_csv(FOLDER/'visits.csv',index=False)
    r=[]
    for day in ['second','reverse','both']:
        df=t if day=='both'else t[t.day==(2 if day=='second'else 1)]
        d=df.groupby(['head','phase','method','i'],as_index=False)[METRICS].mean()
        for (h,phase),q in d.groupby(['head','phase']):
            m={s:w.set_index('i').sort_index()for s,w in q.groupby('method')}
            for s,a in m.items():
                if s=='current':continue
                for k in METRICS:
                    r.append(dict(day=day,head=h,phase=phase,reference=s,metric=k,now=m['current'][k].mean(),
                                  old=a[k].mean(),**assess((m['current'][k]-a[k]).to_numpy(),630)))
    d=pd.DataFrame(r)
    tab(630,'effects',d)
    v=d[(d.day=='second')&(d.metric=='opposite')&(d.reference=='alternate')]
    p=v[(v.phase=='proximal')&v['head'].isin(['mdm14','mdm6'])].copy()
    assert len(p)==2
    p['holm']=holm(p.p_sign)
    tab(630,'primary',p)
    print(v[['head','phase','now','old','mean','lo','hi','better','worse','p_sign']].round(6).to_string(index=False))
    print(p[['head','holm']].to_string(index=False))


if __name__=='__main__':run()
