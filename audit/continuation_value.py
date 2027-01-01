"""S766/S767. Controlled replay on full recordings, not natural decisions."""
from concurrent.futures import ProcessPoolExecutor
from math import comb
from itertools import combinations
import numpy as np,pandas as pd
from continuation_stop import ROOT,BASE,ALL,KEY,OUT,MODELS,tab,seal,path,files
from continuation import exposure,freeze,audit_moments,estimate
from layout_readout import correct,paired
from typing_packets import digest

SAVE=BASE/'s766audit'


def uniform(n,m,job):
    if comb(n,m)<=6000:
        return np.asarray(list(combinations(range(n),m))),True
    rng=np.random.default_rng([767,ALL.index(job)])
    a=np.argpartition(rng.random((4096,n)),m-1,axis=1)[:,:m]
    return a,False


def check(x,z,idx,exhaustive,expected):
    # Draw indicators and a separate exact second moment calculation.
    b=len(idx);n,h=x.shape;m=idx.shape[1]
    w=np.zeros((b,n),float)
    w[np.arange(b)[:,None],idx]=1./m
    np.testing.assert_allclose(w.sum(1),1.,rtol=1.e-14)
    ans=estimate(z,idx[0],x[idx[0]])
    C=np.full((n,n),m*(m-1)/(n*(n-1)))
    np.fill_diagonal(C,m/n)
    C=C/m**2-1/n**2
    err={}
    for k,d in [('adjusted',x-z),('plain',x)]:
        target=d.mean(0)
        realized=w@d
        diff=realized-target
        np.testing.assert_allclose(diff[0]+x.mean(0),ans[k],atol=1.e-12)
        direct=(d*(C@d)).sum(0)
        np.testing.assert_allclose(direct,expected[k]['curve'],atol=1.e-13)
        avg=d.mean(1)
        np.testing.assert_allclose(avg@C@avg,expected[k]['average'],atol=1.e-13)
        sq=(diff*diff).mean(0)
        err[k+'_draw']=sq.mean()
        err[k+'_bias']=diff.mean()
        if exhaustive:
            np.testing.assert_allclose(sq,direct,atol=2.e-12)
            np.testing.assert_allclose(diff.mean(0),0.,atol=2.e-12)
    return err


def one(job):
    g,i,v=job
    with np.load(path(job,OUT))as z:
        assert z['labels'].tolist()==MODELS
        q=z['choice'];e=z['lengths'];cross=z['crossed']
    with np.load(path(job,KEY))as z:
        d=z['design'];y=z['answer'];f=z['truth']
    n,h,p=d.shape
    a=d[np.arange(n),:,y]
    assert np.array_equal(a.ravel(),f)
    assert q.shape==(4,n,h,p)
    age=np.arange(h)
    top=q[:,np.arange(n),:,y].transpose(1,0,2)
    assert top.shape==(len(MODELS),n,h)
    t=a[np.arange(n),e-1]
    assigned=a[:,e-1]
    assert np.array_equal(np.diag(assigned),t)
    # Every physical duration appears once in every row under n cyclic shifts.
    z=np.arange(n)
    batches=e[(z[:,None]+z)%n]
    assert np.array_equal(np.array([a[j,batches[:,j]-1]for j in z]).mean(),assigned.mean())
    m=(n+4)//5
    draws,all_draws=uniform(n,m,job)
    keep=e.max();sel=slice(keep)
    base=dict(panel=g,person=i,visit=v,actions=n,horizon=h,at_risk=keep,
        early=(e<h).sum(),terminal=t.mean(),allocated=assigned.mean(),endpoint=t.mean()-assigned.mean(),
        first=a[:,0].mean(),at_cap=(e==h).sum(),evaluations=n*h)
    perf=[];cost=[]
    for k,name in enumerate(MODELS):
        x=top[k];frozen=freeze(x,e)
        assert np.array_equal(x,np.stack([q[k,j,:,y[j]]for j in z]))
        u=exposure(x,e)
        # Check the exact random length-allocation reference at every tick.
        alt=x[:,np.minimum(e[:,None]-1,age)].mean((0,1))
        np.testing.assert_allclose(alt,u['random_frozen'],rtol=0,atol=1.e-12)
        active=np.array([x[e>j,j].mean()for j in range(keep)])
        np.testing.assert_allclose(u['active'][sel],active,atol=1.e-12)
        np.testing.assert_allclose(u['frozen'],frozen.mean(0),atol=1.e-12)
        b={t:u[t][sel].mean()for t in ['active','full','frozen','random_active','random_frozen']}
        shift=b['frozen']-b['active'];control=b['random_frozen']-b['random_active']
        perf.append(dict(**base,model=name,**b,active_gap=b['full']-b['active'],
            freeze_gap=shift,allocation_gap=control,extra=shift-control,
            requested=x[:,-1].mean(),three=x[:,2].mean(),exit=frozen[:,-1].mean(),
            all_steps=x.mean(),held_steps=frozen.mean(),assigned_exit=alt[-1]))
        moments=audit_moments(x,e,m)
        chk=check(x,frozen,draws,all_draws,moments)
        sq=(moments['existing']-moments['target'])**2
        cost.append(dict(panel=g,person=i,visit=v,model=name,sample=m,actions=n,all_t=all_draws,
              draws=len(draws),**chk,all_cost=n*h,required=moments['required'],ordinary=moments['ordinary'],
              fraction=moments['required']/(n*h),initial=moments['ordinary']/(n*h),
              frozen=sq.mean(),frozen_end=sq[-1],frozen_area=(frozen.mean()-x.mean())**2,
              active=np.mean((u['active'][sel]-u['full'][sel])**2),
              plain=moments['plain']['curve'].mean(),plain_end=moments['plain']['curve'][-1],
              plain_area=moments['plain']['average'],adjusted=moments['adjusted']['curve'].mean(),
              adjusted_end=moments['adjusted']['curve'][-1],adjusted_area=moments['adjusted']['average']))
    return perf,cost


def aggregate(q,num):
    summary=[];tests=[]
    ref=pd.read_csv(ROOT/'results/S752/held.csv').set_index(['panel','method'])
    for (g,model),a in q.groupby(['panel','model']):
        b=a.groupby('person').mean(numeric_only=True)
        meta=dict(panel=g,model=model,participants=len(b),histories=len(a),commands=a.actions.sum())
        if num==766:
            np.testing.assert_allclose(b.requested.mean(),ref.loc[(g,model),'command'],rtol=0,atol=1.e-11)
            M=dict(endpoint=(b.terminal,b.allocated),active_gap=(b.full,b.active),
                extra=(b.freeze_gap,b.allocation_gap))
            summary.append(dict(**meta,**b.drop(columns=['actions','visit','horizon','at_risk',
              'early','at_cap','evaluations']).mean().to_dict(),early=a.early.sum()))
        else:
            M=dict(versus_plain=(b.plain,b.adjusted),versus_freeze=(b.frozen,b.adjusted))
            row=dict(**meta,**b.drop(columns=['actions','visit','sample','draws','all_t','required','ordinary',
               'all_cost']).mean().to_dict(),sampled=a['sample'].sum(),weighted_cost=a.required.sum()/a.all_cost.sum(),
                weighted_ordinary=a.ordinary.sum()/a.all_cost.sum(),exact_histories=a.all_t.sum())
            for p in ['adjusted','plain','frozen']:
                row['rmse_'+p]=np.sqrt(row[p])
            row['relative_reduction']=1-row['adjusted']/row['plain']if row['plain']else np.nan
            summary.append(row)
        if model=='unit_oas':
            for key,(x,y)in M.items():
                tests.append(dict(**meta,effect=key,a=x.mean(),b=y.mean(),**paired(x-y,num)))
    assert len(tests)==(18 if num==766 else 12)
    correct(tests)
    for k,r in [('primary',tests),('levels',summary),
        ('readout',[digest([SAVE/f'{num}.csv'])])]:tab(num,k,r)
    print(pd.DataFrame(tests)[['panel','effect','a','b','change','wins','losses','ties','holm']].round(5).to_string(index=False))
    if num==767:print(pd.DataFrame(summary).query("model=='unit_oas'")[['panel','fraction',
         'rmse_adjusted','rmse_plain','rmse_frozen','relative_reduction']].round(4).to_string(index=False))


def main():
    seal()
    assert files(OUT)==pd.read_csv(ROOT/'results/S766/seal.csv').to_dict('records')[0]
    with ProcessPoolExecutor(3)as pool:sets=list(pool.map(one,ALL))
    SAVE.mkdir(exist_ok=True)
    for j,num in enumerate([766,767]):
        q=pd.DataFrame([r for t in sets for r in t[j]])
        assert q.actions.sum()==4*6426
        q.to_csv(SAVE/f'{num}.csv',index=False)
        aggregate(q,num)


if __name__=='__main__':main()
