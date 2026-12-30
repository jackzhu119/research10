"""S724 and S727. Independent third-file role recovery with no invented key map."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np,pandas as pd
from lead_external_lock import (verify,check,data,project,file,seal,STUDY,PAIR,THREE,arm,
                                save,tab,BASE,ROOT)
from bipolar_choice import evaluate
from lead_identity import measure
from typing_packets import digest
from spare_outcome import points,METRICS
from impact_value import stats,finish
from rest_compare import holm

P=BASE/'s724verified';T=BASE/'s727verified'
LABELS=['within_auc','both_targets']
BASIS=['reuse','prescribed','fresh','donor_choice','uniform','hindsight_common','dense']


def outcomes(scores,y):
    """Joint top-2 credit under uniform tie breaking, no family assumptions."""
    a=scores.reshape(-1,12)
    z=y.reshape(-1,12)
    if a.shape!=z.shape or not np.isfinite(a).all()or not np.isin(z,[0,1]).all()or (z.sum(1)!=2).any():
        raise ValueError('Expected complete repetitions of 12 with exactly two targets')
    p=a[z==1].reshape(-1,2)
    u=a[z==0].reshape(-1,10)
    d=p[:,:,None]-u[:,None,:]
    auc=((d>0)+.5*(d==0)).mean((1,2))
    lo=p.min(1);maxneg=u.max(1)
    r=(p==lo[:,None]).sum(1)
    tied=(u==lo[:,None]).sum(1)+r
    credit=(maxneg<=lo)/np.where(r==1,tied,tied*(tied-1)/2)
    # Cross-check at the second-highest score. Enumerate all 66 pairs in check_ties.
    # The target indices must contain all strict winners at the second highest level.
    q=np.sort(a,axis=1)[:,-2,None]
    high=a>q;tie=a==q
    m=high.sum(1)
    valid=~((high&(z==0)).any(1)|((a<q)&(z==1)).any(1))
    b=tie.sum(1)
    np.testing.assert_array_equal(credit,valid/np.where(m==1,b,b*(b-1)/2))
    return np.stack([auc,credit],axis=0)


def assess(i):
    x,y,_,_=data(i,3)
    with np.load(file(i,PAIR))as a:
        edges=a['pairs'];models=a['directions'];w=a['rank'];dense=a['dense']
    v=np.stack([outcomes(project(x)@dense[:-1]+dense[-1],y)]).mean(-1)[0]
    utility=[]
    for hh in models:
        u=[]
        for e,h in zip(edges,hh):
            score=evaluate(x[:,e],(h[:-1],h[-1]))
            u.append(outcomes(score,y).mean(1))
        utility.append(np.stack(u).T)
    utility=np.stack(utility)
    assert utility.shape==(2,2,496)
    save(file(i,P),utility=utility,dense=v)
    with np.load(file(i,THREE))as f:
        sites=f['triples'];par=f['parameters']
        idx=f['survivors'];prob=f['probability']
        np.testing.assert_array_equal(f['methods'],arm.METHODS)
    full=np.stack([outcomes(arm.predict(x[:,t],(h[:-1],h[-1])),y).mean(1)for t,h in zip(sites,par)])
    spare=np.stack([points(utility[1,j],idx,full[:,j],prob,v[j])for j in range(2)])
    np.testing.assert_allclose(spare[:,:,3],np.tile((utility[1]@arm.weights(w[0]))[:,None],(1,4)),atol=1e-12)
    save(file(i,T),full=full,values=spare,methods=arm.METHODS,metrics=METRICS)
    return w,utility,v,spare,len(y)//12


def summary(rows):
    rank,u,dense,spare,n=map(np.stack,zip(*rows))
    prop=np.stack([arm.weights(x)for x in rank[:,0]])
    second=np.stack([arm.weights(x)for x in rank[:,1]])
    other=np.stack([arm.weights(np.delete(rank[:,0],i,axis=0).mean(0))for i in range(len(prop))])
    primary=[];controls=[];levels=[];tests=[];allrows=[]
    for k,key in enumerate(LABELS):
        raw=u[:,0,k,:];use=u[:,1,k,:]
        def via(q):return np.sum(q*use,axis=1)
        presc=via(prop);reuse=np.sum(raw*prop,axis=1)
        r=measure('BI2015a',key,[(prop[None],use[None],use[None])],724,
                  P/f'permutation-{k}.npz',regime='prescribed')
        np.testing.assert_allclose(presc.mean(),r['own'])
        primary.append(dict(metric=key,reference='reassign',n=len(use),units=sum(n),
             prescribed=r['own'],baseline=r['shuffle'],mean=r['advantage'],lo=r['lo'],hi=r['hi'],
             p=r['p_perm'],test='one_sided_permutation'))
        a=stats(presc-reuse,724)
        primary.append(dict(metric=key,reference='reuse',n=len(use),units=sum(n),
            prescribed=presc.mean(),baseline=reuse.mean(),mean=a['mean'],lo=a['lo'],hi=a['hi'],
            p=a['p_sign'],better=a['better'],worse=a['worse'],tied=a['tied'],test='two_sided_sign'))
        controls.append(dict(metric=key,n=len(use),units=sum(n),reuse=reuse.mean(),prescribed=presc.mean(),
            reassigned=r['shuffle'],other_only=r['different'],fresh=via(second).mean(),donor_choice=via(other).mean(),
            uniform=use.mean(),hindsight_common=r['oracle'],dense=dense[:,k].mean(),
            sim_mean=r['sim_mean'],permutations=r['permuted'],exceed=r['exceed']))
        for j,m in enumerate(arm.METHODS):
            levels.append(dict(metric=key,method=m,people=len(use),units=sum(n),
                         **dict(zip(METRICS,spare[:,k,j].mean(0)))))
            if m=='protected':continue
            for v,regime in enumerate(METRICS[:3]):
                z=spare[:,k,0,v];b=spare[:,k,j,v]
                row=dict(metric=key,case=regime,reference=m,protected=z.mean(),baseline=b.mean(),**stats(z-b,727))
                allrows.append(row)
                if v<2 and m=='intact':tests.append(row)
    adj=holm([r['p']for r in primary])
    tab(724,'primary',[{**r,'holm':p}for r,p in zip(primary,adj)])
    tab(724,'controls',controls)
    assert len(tests)==len(primary)==4
    finish(727,tests);tab(727,'controls',levels);tab(727,'contrasts',allrows)
    tab(724,'outcome_seal',[seal(P),digest(sorted(P.glob('permutation*.npz')))])
    tab(727,'outcome_seal',[seal(T)])


def check_ties():
    rng=np.random.default_rng(724)
    x=rng.integers(4,size=(1000,12));y=np.tile([1,1]+[0]*10,(len(x),1))
    z=outcomes(x,y)[1]
    q=np.array([x[:,i]+x[:,j]for i,j in combinations(range(12),2)]).T
    w=q==q.max(1,keepdims=True)
    np.testing.assert_array_equal(z,w[:,0]/w.sum(1))


def main():
    verify();check();check_ties()
    with ProcessPoolExecutor(max_workers=3)as pool:summary(list(pool.map(assess,STUDY)))
    for n in [724,727]:
        print(pd.read_csv(ROOT/f'results/S{n}/primary.csv').round(6).to_string(index=False))


if __name__=='__main__':main()
