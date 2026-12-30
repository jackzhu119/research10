"""S700/701: score locked paired predictions; bootstrap donors and recipients.
Do not count trials, heads or projections as additional participants.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.special import expit
from paired_risk import (BASE,ROOT,tab,save,file,verify,reference,source,heads,load,
                          PANELS,RISK,CHOOSE)
from quiet_precision import grouped
from quiet_risk import ErrorCurve,brier
from direction_audit import adjust,stats,compare,first
from impact_value import tails

OUT=BASE/'s700score'
ACT=BASE/'s701score'
B=10000


def boot(g,truth,v,decision):
    """Hold fitted task decoders fixed. Refit all four foreign calibrations."""
    rng=np.random.default_rng(700)
    blocks=source(g)
    x,e=[np.concatenate(a)for a in zip(*blocks)]
    q,err,_,_,_=truth
    def weights(n):return rng.multinomial(n,np.ones(n)/n,B)
    w=np.vstack([np.ones(len(x),int),np.concatenate([weights(len(block[0]))for block in blocks],1)])
    wt=np.vstack([np.ones(len(q)),weights(len(q))])/len(q)
    worst=[];risks=[]
    for j in range(2):
        vals=[]
        for k in range(2):
            s=j^k
            coef,_=grouped(w,x[:,s],e[:,j])
            for r in (0,1,37,B):
                idx=np.repeat(np.arange(len(x)),w[r])
                m=ErrorCurve.fit(x[idx,s],e[idx,j])
                np.testing.assert_allclose([m.left,m.right,m.slope],coef[r],atol=1.e-9,rtol=0)
            z=(2*q[:,s].mean(1)-1)[:,None]*np.array([1.,-1.])
            p=expit(coef[:,None,:2]+z[None]*coef[:,None,2:])
            np.testing.assert_allclose(p[0],v[:,j,k],rtol=0,atol=1.e-11)
            vals.append(brier(p,err[:,j]).mean(-1))
            if k==0:worst.append(p.max(-1))
        risks.append(vals[1]-vals[0])
    gain=(wt*np.mean(risks,axis=0)).sum(1)
    choose=np.argmin(np.stack(worst,axis=-1),axis=-1)
    fixed=np.argmin(w@e.max(2),axis=1)
    assert fixed[0]==int(decision['fixed'])
    np.testing.assert_array_equal(choose[0],decision['choice'])
    return wt,gain,choose,fixed


def pick(arr,which):return arr[np.arange(len(arr)),which]


def score(g):
    truth=reference(g)
    q,e,z,c,observed=truth
    policy=load(CHOOSE,g)
    v=load(RISK,g)['prob']
    own=v[:,:,0];cross=v[:,:,1]
    assert v.shape==(len(q),2,2,2)
    a=compare(own,cross,e)
    b=brier(cross,e).mean(-1)-brier(own,e).mean(-1)
    np.testing.assert_allclose(a.sum(-1),b,rtol=0,atol=1.e-15)
    f=np.stack([first(cross[:,j],c,z[:,j])-first(own[:,j],c,z[:,j])for j in range(2)],axis=1)
    wt,gain,choose,fixed=boot(g,truth,v,policy)
    np.testing.assert_allclose(gain[0],b.mean(),atol=1.e-11,rtol=0)
    save(file(OUT,g),parts=a,first=f,bootstrap=gain[1:])
    main=dict(panel=g,**stats(b.mean(-1),700),level=a[:,:,0].mean(),direction=a[:,:,1].mean(),
               first=f.mean(),equal_vote_people=int(sum(q[:,0].sum(1)==q[:,1].sum(1))),
               joint_lo=tails(gain[1:])['low'],joint_hi=tails(gain[1:])['high'])
    detail=[dict(panel=g,head=h,n=len(e),own=brier(own[:,j],e[:,j]).mean(),
        crossed=brier(cross[:,j],e[:,j]).mean(),mean=b[:,j].mean(),first=f[:,j].mean(),
        level=a[:,j,0].mean(),direction=a[:,j,1].mean())for j,h in enumerate(heads(g))]
    effect=[];levels=[];ledger={}
    idx=choose[0];base=int(fixed[0])
    np.testing.assert_array_equal(idx,own.max(2).argmin(1))
    for m,s in [('minrecall',1-e.max(2)),('ba',1-e.mean(2)),('first',1-z),('accuracy',1-observed)]:
        out=pick(s,idx)
        levels.append(dict(panel=g,metric=m,n=len(s),head0=heads(g)[0],head1=heads(g)[1],
                           level0=s[:,0].mean(),level1=s[:,1].mean(),selected=out.mean(),
                           fixed=s[:,base].mean(),uniform=s.mean(),changed=int(sum(idx!=base)),
                           best_constant=s.mean(0).max(),oracle=s.max(1).mean()))
        if m not in ('minrecall','ba'):continue
        y=pick(s,choose)
        assert y.shape==wt.shape
        for ref,r in [('fixed',s[:,fixed].T),('uniform',s.mean(1)[None,:])]:
            boot_gain=(wt*(y-r)).sum(1)
            point=out-r[0]
            np.testing.assert_allclose(point.mean(),boot_gain[0],rtol=0,atol=1.e-14)
            bounds=tails(boot_gain[1:])
            effect.append(dict(panel=g,metric=m,reference=ref,**stats(point,701),
                 joint_lo=bounds['low'],joint_hi=bounds['high']))
            ledger[m+'_'+ref]=point
            ledger[m+'_'+ref+'_boot']=boot_gain[1:]
    save(file(ACT,g),**ledger,selected=idx,fixed=base,
               switches_in_resampled_fit=(choose[1:]!=idx).sum(1),
               fixed_alternative=int((fixed[1:]!=base).sum()))
    return main,detail,effect,levels


def main():
    verify()
    with ProcessPoolExecutor(2)as pool:
        out=list(pool.map(score,PANELS))
    a=adjust([x[0]for x in out])
    tab(700,'primary',a);tab(700,'head',[v for x in out for v in x[1]])
    tab(701,'levels',[v for x in out for v in x[3]])
    print(pd.DataFrame(a).to_string(index=False))
    for key in ['minrecall','ba']:
        group=adjust([v for x in out for v in x[2]if v['metric']==key])
        assert len(group)==10
        tab(701,key,group)
        print(pd.DataFrame(group)[['panel','metric','reference','mean','lo','hi','better','worse','holm']].to_string(index=False))


if __name__=='__main__':main()
