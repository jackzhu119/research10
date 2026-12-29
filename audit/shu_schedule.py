"""S635. Score schedules without using any EEG or any recipient role in the lookup.
Predictions cover *all* slots. Foot trials are dropped only after freezing.
"""
import sys
import numpy as np,pandas as pd
from shu_archive import EV,BASE,TS,ROOT,markers,tab,save
from shu_predict import PEOPLE,key,seal,read
from typing_packets import digest
from rest_compare import assess

OUT=BASE/'s635order'
READ=BASE/'s635summary'


def matrix(k,g):
    _,y=markers((EV/(k+'.bdf')).read_bytes())
    h=20*g;w=np.cumsum(y==9)
    a=np.zeros((5,h),'i1')
    for j in range(5):
        r=y[(w==j)&np.isin(y,[1,2,3])]
        if len(r)==h:a[j]=np.where(r==1,-1,np.where(r==2,1,0))
    return a


def forecast():
    v={}
    for g,n in PEOPLE.items():
        for visit in (1,2,3):
            template=matrix(key(g,1,visit),g)
            tests=range(2,n+1)
            v[f'script_{g}_{visit}']=np.stack([template]*len(tests))
            if visit>1:
                v[f'prior_{g}_{visit}']=np.stack([matrix(key(g,p,visit-1),g)for p in tests])
    f=OUT/'all.npz'
    save(f,**v)
    tab(635,'seal',[digest([f])])


def chance(items,g,seed):
    """Duplicate prompts share the identical within-block permutation.

    Sum y*x/(2*n) across tasks/persons. The 0.5 intercept includes every
    unresolved hand slot. The resulting table has blocks x target x source.
    """
    h=g*20
    cross=np.zeros((5,h,h))
    for target,source,n in items:
        cross+=np.einsum('bi,bj->bij',target.astype(float),source)/(2*n*len(items))
    observed=.5+np.trace(cross,axis1=1,axis2=2).sum()
    null_mean=.5+cross.sum()/h
    rng=np.random.default_rng([635,g,seed])
    perm=rng.permuted(np.broadcast_to(np.arange(h),(10000,5,h)),axis=2)
    null=.5+cross[np.arange(5)[None,:,None],np.arange(h),perm].sum((1,2))
    p=(1+np.sum(abs(null-null_mean)>=abs(observed-null_mean)-1.e-12))/10001
    return observed,null_mean,float(null.std()),p


def score():
    seal()
    f=OUT/'all.npz'
    assert digest([f])==pd.read_csv(ROOT/'results/S635/seal.csv').iloc[0].to_dict()
    with np.load(f)as q:forecasts=dict(q)
    rows=[];summaries=[];consistency=[]
    READ.mkdir(exist_ok=True)
    for g,n in PEOPLE.items():
        for method in ['script','prior']:
            all_cases=[]
            for v in [1,2,3]:
                if v==1 and method=='prior':continue
                cases=[]
                for i in range(2,n+1):
                    k=key(g,i,v)
                    a=matrix(k,g);b=forecasts[f'{method}_{g}_{v}'][i-2]
                    with np.load(TS/'truth'/(k+'.npz'))as q:
                        y=q['hand']
                        block=q['entire_block'];rank=q['rank']
                        test=np.isin(q['labels'],[1,2])
                        valid=q['complete_block'][test]
                        p=b[block[test],rank[test]]*valid
                        assert np.array_equal(np.where(q['labels'][test]==1,0,1),y)
                        item=(a,b,len(y))
                        cases.append(item);all_cases.append(item)
                        complete=int(q['complete'])
                    scores=read(k)
                    eeg=(scores['intact_task'][0]>scores['intact_first'][0])
                    result=np.where(p==0,.5,(p>0)==y)
                    confirm=.5+(a.astype(float)*b).sum()/(2*len(y))
                    assert abs(confirm-result.mean())<1.e-12
                    agree=int(np.array_equal(a,b)and complete and not (b==0).all(1).any())
                    rows.append(dict(panel=g,method=method,day=v,i=i,hands=len(y),usable=int((p!=0).sum()),
                        hits=float(result.sum()),accuracy=result.mean(),complete=complete,exact=agree,
                        eeg=float(np.mean(eeg==y)),eeg_match=float(np.where(p==0,.5,(p>0)==eeg).mean())))
                obs,ref,sd,p=chance(cases,g,v)
                consistency.append(dict(panel=g,method=method,day=v,observed=obs,null_mean=ref,null_sd=sd,p=p))
            obs,ref,sd,p=chance(all_cases,g,4)
            a=pd.DataFrame([r for r in rows if r['panel']==g and r['method']==method])
            z=a.groupby('i').mean(numeric_only=True)
            np.testing.assert_allclose(z.accuracy.mean(),obs)
            summaries.append(dict(panel=g,method=method,days=a.day.nunique(),visits=len(a),complete=a.complete.sum(),
              duplicates=a.exact.sum(),hits=a.hits.sum(),hands=a.hands.sum(),usable=a.usable.sum(),
              eeg=z.eeg.mean(),eeg_alignment=z.eeg_match.mean(),null_mean=ref,null_sd=sd,p=p,
              **assess(z.accuracy.to_numpy(),635)))
    pd.DataFrame(rows).to_csv(READ/'schedule.csv',index=False)
    tab(635,'byvisit',consistency);tab(635,'schedule',summaries)
    print(pd.DataFrame(summaries)[['panel','method','n','visits','complete','duplicates','hands','usable',
                'mean','lo','hi','null_mean','p','eeg']].round(6).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='forecast':forecast()
    else:score()
