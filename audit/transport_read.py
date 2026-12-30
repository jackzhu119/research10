"""S672. Score sealed predictions separately for the two external acquisitions."""
import numpy as np,pandas as pd
from transport_splits import (ALL,REC,CONFIG,BASE,ROOT,inputs,PRE,tab,splits,save,digest,verify,file)
from transport_fit import path,paths,KINDS
from benchmark_plan import auc
from verify_impact import ranks
from fold_exposure import probe,combine
from impact_value import stats,finish

RES=BASE/'s672read'


def check():
    verify()
    t=pd.read_csv(ROOT/'results/S672/seal.csv').set_index('panel')
    for g in REC:assert digest(paths(g))==t.loc[g].to_dict()


def pairs(y,s,fold,width=None):
    c=np.arange(len(y))//width if width else np.zeros_like(y)
    a=ranks(c,fold,y,s,int(c.max())+1).sum(0)
    assert a[0]>0 and a[0]%2==0
    return int(a[0]//2),a[1:]/a[0]


def read(g,i):
    with np.load(file(PRE,g,i))as a:
        pred={k:a[k].item()for k in a}
    _,role,raw,_=inputs(g,i)
    y=role.ravel();raw=raw.ravel()
    n,k,R,U=CONFIG[g]
    fs=splits(g,i)
    joint=fs['event'].astype(int)*5+fs['group']
    groups=np.arange(len(y)).reshape(role.shape)
    rows=[];fixed=[];cache={}
    for mode,f in fs.items():
        q,h,bad=probe(y,groups,f,n,k,check=True)
        assert not bad and not np.any((h!=0)&((h>0)!=y))
        if mode=='group':assert not h.any()and np.all(q==k/n)
        a=auc(y,f,raw);b=auc(y,f,combine(raw,h))
        fixed.append(dict(panel=g,person=i,plan=mode,events=len(y),forced=np.count_nonzero(h),wrong=0,
                observed=auc(y,f,q),fixed=a,joint=b,gain=b-a,fraction=np.mean(h!=0),
                expected=pred['session_auc']if mode=='event'else .5,
                expected_gain=pred['fixed_increment']if mode=='event'else 0.,
                expected_fraction=pred['fraction_forced']if mode=='event'else 0.))
        scores=np.full((2,len(y)),np.nan)
        for j in range(5):
            with np.load(path(g,i,mode,j))as z:
                ix=z['test']
                np.testing.assert_array_equal(ix,np.flatnonzero(f==j))
                assert z['models'].tolist()==KINDS
                scores[:,ix]=z['scores']
        assert np.isfinite(scores).all()
        for model,s in zip(KINDS,scores):
            both=combine(s,h)
            a=auc(y,f,s);b=auc(y,f,both)
            count,t=pairs(y,[s,both],joint)
            within,u=pairs(y,[s,both],joint,n*R)
            number,p=pairs(y,[s,both],f)
            if mode=='event':
                np.testing.assert_allclose(p,[a,b],atol=1.e-12,rtol=0)
            else:
                assert a==b and t[0]==t[1]and u[0]==u[1]
            rows.append(dict(panel=g,person=i,model=model,plan=mode,events=len(y),
                 full_pairs=number,common_pairs=count,within_pairs=within,ordinary=a,augmented=b,
                 gain=b-a,pooled=p[0],common=t[0],common_augmented=t[1],within=u[0],within_augmented=u[1]))
            cache[model+'_'+mode]=s
        cache[mode+'_force']=h
    save(file(RES,g,i),**cache)
    return rows,fixed


def main():
    check()
    raw=[read(g,i)for g,i in ALL]
    d=pd.DataFrame([r for a,b in raw for r in a])
    f=pd.DataFrame([r for a,b in raw for r in b])
    pri=[];detail=[];levels=[];fixed=[];err=[]
    for (g,mode),t in f.groupby(['panel','plan']):
        fixed.append(dict(panel=g,plan=mode,n=len(t),events=t.events.sum(),forced=t.forced.sum(),wrong=t.wrong.sum(),
                **{m:t[m].mean()for m in ['fraction','observed','fixed','joint','gain']}))
        for value,target in [('observed','expected'),('gain','expected_gain'),('fraction','expected_fraction')]:
            z=stats(t[value]-t[target],672)
            err.append(dict(panel=g,plan=mode,statistic=value,mean=t[value].mean(),forecast=t[target].mean(),
              error=z['mean'],lo=z['lo'],hi=z['hi'],participant_mae=abs(t[value]-t[target]).mean()))
    for (g,model),v in d.groupby(['panel','model']):
        a=v[v.plan=='event'].set_index('person').sort_index()
        b=v[v.plan=='group'].set_index('person').sort_index()
        assert list(a.index)==REC[g][1]==list(b.index)
        np.testing.assert_array_equal(a.common_pairs,b.common_pairs)
        np.testing.assert_array_equal(a.within_pairs,b.within_pairs)
        for mode,t in [('event',a),('group',b)]:
            levels.append(dict(panel=g,model=model,plan=mode,n=len(t),
                        **{k:int(t[k].sum())for k in ['events','full_pairs','common_pairs','within_pairs']},
                        **{k:t[k].mean()for k in ['ordinary','augmented','gain','pooled','common','common_augmented',
                                                   'within','within_augmented']}))
        for m in ['ordinary','augmented','gain','common','common_augmented','within','within_augmented']:
            x=a[m].values;y=b[m].values
            row=dict(panel=g,model=model,endpoint=m,event=x.mean(),group=y.mean(),**stats(x-y,672))
            if m=='ordinary':pri.append(row)
            detail.append({k:v for k,v in row.items()if k!='p_sign'})
    assert len(pri)==4
    finish(672,pri);tab(672,'levels',levels);tab(672,'contrasts',detail)
    tab(672,'reference',fixed);tab(672,'error',err)


if __name__=='__main__':main()
