"""S671. After fit seal: rank score comparisons and training-label exposure.
The official metric is mean ROC AUC across folds. Common-pair checks instead
pool the same held positive-negative pairs for both conditions. These answer
different questions when fold sizes differ.
"""
from collections import defaultdict
import numpy as np,pandas as pd
from benchmark_models import (BASE,ROOT,files,IDS,ARMS,verify_splits,features,
                             KINDS,splits,save,digest,tab)
from benchmark_plan import auc
from verify_impact import ranks
from fold_exposure import probe,combine
from impact_value import stats,finish

RES=BASE/'s671read'


def check():
    verify_splits()
    d=[files(i,k,j)for i in IDS for k in ARMS for j in range(5)]
    assert digest(d)==pd.read_csv(ROOT/'results/S671/seal.csv').iloc[0].to_dict()


def pairs(y,s,block,character):
    c=np.arange(len(y))//195 if character else np.zeros_like(y)
    r=ranks(c,block,y,s,int(c.max())+1)
    sums=r.sum(0)
    assert sums[0]>0 and sums[0]%2==0
    return int(sums[0]//2),sums[1:]/sums[0]


def read(i):
    _,_,_,y,_,groups=features(i)
    fs=splits(i)
    overlap=fs['event']*5+fs['group']
    records=[];queues={}
    for mode,f in fs.items():
        score=np.full((len(KINDS),len(y)),np.nan)
        for j in range(5):
            with np.load(files(i,mode,j))as a:
                te=a['test']
                np.testing.assert_array_equal(te,np.flatnonzero(f==j))
                assert a['models'].tolist()==KINDS
                score[:,te]=a['scores']
        assert np.isfinite(score).all()
        q,h,bad=probe(y,groups,f,check=True)
        assert not bad and not np.any((h!=0)&((h>0)!=y))
        if mode=='group':assert not np.any(h)
        for model,s in zip(KINDS,score):
            joint=combine(s,h)
            a=auc(y,f,s);b=auc(y,f,joint)
            count,t=pairs(y,[s,joint],overlap,False)
            n,u=pairs(y,[s,joint],overlap,True)
            num,p=pairs(y,[s,joint],f,False)
            # All class counts are equal in the event folds. Independent rank
            # algorithm must match the library's average of fold-level AUCs.
            if mode=='event':np.testing.assert_allclose(p,[a,b],atol=1e-12,rtol=0)
            else:
                np.testing.assert_array_equal(t,np.full(2,t[0]))
                np.testing.assert_array_equal(u,np.full(2,u[0]))
                assert a==b
            records.append(dict(person=i,model=model,plan=mode,events=len(y),full_pairs=num,common_pairs=count,
                  within_pairs=n,ordinary=a,augmented=b,gain=b-a,pooled=p[0],common=t[0],common_augmented=t[1],
                  within=u[0],within_augmented=u[1]))
            queues[model+'_'+mode]=s
        queues[mode+'_force']=h
    save(RES/f'p{i:02d}.npz',**queues)
    return records


def main():
    check()
    d=pd.DataFrame([x for i in IDS for x in read(i)])
    pri=[];detail=[];levels=[]
    for model,v in d.groupby('model'):
        a=v[v.plan=='event'].set_index('person').sort_index()
        b=v[v.plan=='group'].set_index('person').sort_index()
        assert list(a.index)==IDS==list(b.index)
        np.testing.assert_array_equal(a.common_pairs,b.common_pairs)
        np.testing.assert_array_equal(a.within_pairs,b.within_pairs)
        for mode,t in [('event',a),('group',b)]:
            levels.append(dict(model=model,plan=mode,n=len(t),
                        **{k:int(t[k].sum())for k in ['events','full_pairs','common_pairs','within_pairs']},
                        **{k:t[k].mean()for k in ['ordinary','augmented','gain','pooled','common','common_augmented',
                                                   'within','within_augmented']}))
        for m in ['ordinary','augmented','gain','common','common_augmented','within','within_augmented']:
            x=a[m].values;y=b[m].values
            row=dict(model=model,endpoint=m,event=x.mean(),group=y.mean(),**stats(x-y,671))
            if m=='ordinary':pri.append(row)
            detail.append({k:v for k,v in row.items()if k!='p_sign'})
    assert len(pri)==2
    finish(671,pri);tab(671,'levels',levels);tab(671,'contrasts',detail)


if __name__=='__main__':main()
