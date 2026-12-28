"""Score fixed predictions only after checking both held manifests."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
from sklearn.covariance import oas
from scipy.stats import rankdata
from priority_external import (BASE,ROOT,OUT,CB,HELD,DRAWS,groups_of,history,draws,
                               name,metric,stamp,seal,tab)
from composition_scores import sign_test
from script_transfer import adjust


def read(p):
    key=name(CB,p,1,'cal')
    y=groups_of(p,'role')['y'].reshape(100,10)
    z=groups_of(p,'display')['code'].reshape(y.shape)
    present=y.any(1)
    assert np.all(y.sum(0)==9)
    assert present.sum()==90
    with np.load(OUT/'queue'/key)as q,np.load(OUT/'model'/key)as m:
        g=q['g']
        np.testing.assert_array_equal(g,np.sort(z,axis=1))
        for i in range(100):
            np.testing.assert_array_equal(q['count'][i,np.argsort(z[i])],q['tally'][i])
        prior=q['prior']
        np.testing.assert_array_equal(prior,np.log(q['count']+.5))
        score=m['eeg'];joint=m['joint']
        np.testing.assert_allclose(joint-score,prior,atol=1.e-10,rtol=0)
        errors=m['check'];f=m['folds']
    x=groups_of(p,'wave')['x']
    for fold in range(5):
        a=x[f!=fold]
        t=y.ravel()[f!=fold]
        u=a[t].mean(0);v=a[~t].mean(0)
        cov,_=oas(a-np.where(t[:,None],u,v),assume_centered=True)
        w=np.linalg.solve(cov,u-v)
        np.testing.assert_allclose(x[f==fold]@w,score.ravel()[f==fold],rtol=1.e-8,atol=1.e-8)
    chosen=np.where(y,z,-1).max(1)
    hist=np.zeros_like(z,int)
    for i in range(1,len(y)):hist[i]=np.isin(z[i],z[i-1])
    votes={'history':hist.astype(float),'queue':prior,'eeg':score,'joint':joint}
    rows=[]
    for h,s in votes.items():
        a,b=metric(s,y)
        rank=rankdata(s[present],axis=1)
        np.testing.assert_allclose(a,((rank[y[present]]-1)/9).mean(),rtol=0,atol=1.e-12)
        rows.append(dict(person=p,model=h,auc=a,top=b))
    a=history(g,chosen[None,:])[0]
    np.testing.assert_allclose(a,rows[0]['auc'])
    # No target-presence information in any forecast above. Use it here
    # only to simulate the two post-lock reference distributions.
    z=draws(g,28,3,DRAWS,10,[567,1,p],known=present)
    rng=np.random.default_rng([567,2,p])
    h=np.take_along_axis(g.T[None,:,:].transpose(0,2,1),rng.integers(10,size=(DRAWS,100,1)),axis=2).squeeze(-1)
    h[:,~present]=-1
    def summary(a):
        hist=history(g,a)
        cnt=np.stack([(a==k).sum(1)for k in range(28)],axis=1)
        adj=((a[:,1:]==a[:,:-1])&(a[:,1:]>=0)).sum(1)
        return np.stack([hist,adj,(cnt>0).sum(1),(cnt>=3).sum(1)],axis=1)
    metrics=np.stack([summary(z),summary(h)])
    return rows,summary(chosen[None,:])[0],metrics,float(errors.max())


def run():
    assert stamp()==pd.read_csv(ROOT/'results/S567/seal.csv').to_dict('records')
    seal(CB,True)
    with ProcessPoolExecutor(3)as pool:r=list(pool.map(read,HELD))
    d=pd.DataFrame([a for w in r for a in w[0]])
    d.to_csv(OUT/'held.csv',index=False)
    v=d.pivot(index='person',columns='model',values=['auc','top'])
    assert len(v)==20
    rng=np.random.default_rng(567);boot=rng.integers(0,len(v),size=(10000,len(v)))
    effects=[];tests=[]
    for key,model in product(['auc','top'],['history','queue','eeg','joint']):
        score=v[key,model].to_numpy()
        comparator='eeg' if model=='joint' else 'chance'
        b=v[key,'eeg'].to_numpy() if model=='joint' else np.full(len(v),.5 if key=='auc'else .1)
        diff=score-b
        lo,hi=np.quantile(diff[boot].mean(1),[.025,.975])
        p,n,q=sign_test(diff)
        row=dict(metric=key,model=model,comparator=comparator,people=len(v),inquiries=90*len(v),
                 base=b.mean(),score=score.mean(),change=diff.mean(),lower=lo,upper=hi,pos=p,neg=n)
        effects.append(row)
        if key=='auc' and model in ('queue','joint'):tests.append(dict(**row,p_raw=q))
    primary=pd.DataFrame(tests)
    primary['p_holm']=adjust(primary.p_raw)
    obs=np.stack([u[1]for u in r])
    sim=np.stack([u[2]for u in r])
    np.savez_compressed(OUT/'conditional.npz',obs=obs,sim=sim)
    mech=[]
    for i,h in enumerate(['shared_priority','uniform']):
        for j,k in enumerate(['history_auc','adjacent_repeats','covered','three_or_more']):
            x=sim[:,i,:,j].mean(0)
            a=obs[:,j].mean()
            l,u=np.quantile(x,[.025,.975])
            mech.append(dict(rule=h,measure=k,people=len(v),draws=len(x),observed=a,
                             predicted=x.mean(),lo=l,hi=u,difference=a-x.mean()))
    tab(567,'tests',primary)
    tab(567,'effects',effects)
    tab(567,'conditional',mech)
    tab(567,'audit',[dict(people=len(v),refits=5*len(v),refit_max=max(a[3]for a in r),inquiries=100*len(v),
        without_target=10*len(v),with_target=90*len(v),slots_per_position=9,observed_distinct_rows=20)])
    print(primary.to_string(index=False))


if __name__=='__main__':run()
