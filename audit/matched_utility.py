"""S689/690. Compare matched score plans, then choose a pipeline using others only.
The event arm's mixed-model command sums cannot be deployed as a character CV.
"""
import numpy as np,pandas as pd
from matched_design import load,record,REPS,ROOT,BASE,path,sessions,KINDS,SETS
from matched_train import SCORE,verify,tab,save
from panel_native import masks
from impact_value import stats,finish
from count_ledger import rate,pairs

READ=BASE/'s690choices'
END=['auc','first','prefix','final']
ARMS=['event','command']


def hits(score,code,target,n):
    """Credit curve, shape (models, commands, cumulative repetitions)."""
    C=len(target);L=len(score)
    a=code.reshape(C,-1,n)
    x=score.reshape(L,C,-1,n)
    index=np.argsort(a,axis=-1)
    # Each repetition contains all n flashes in a different permutation.
    np.testing.assert_array_equal(np.take_along_axis(a,index,axis=-1),np.broadcast_to(np.arange(n),a.shape))
    z=np.take_along_axis(x,index[None],axis=-1).cumsum(2)
    byaxis=z if n==36 else (z[:,:,:,:6,None]+z[:,:,:,None,6:]).reshape(L,C,-1,36)
    table=masks(a.ravel(),n).reshape(*a.shape,36)
    direct=(x[...,None,:]@table[None]).squeeze(-2).cumsum(2)
    np.testing.assert_allclose(direct,byaxis,atol=1e-9,rtol=1e-12)
    best=direct==direct.max(-1,keepdims=True)
    np.testing.assert_array_equal(best,byaxis==byaxis.max(-1,keepdims=True))
    credit=best/best.sum(-1,keepdims=True)
    return np.take_along_axis(credit,target[None,:,None,None],axis=-1)[...,0]


def auc(y,x):
    r=np.zeros(y.shape,int)
    return np.array([rate(pairs(y,s,r))for s in x])


def per_session(key):
    g,i,s=key
    r=record(*key);z=load(*key)
    with np.load(path(SCORE,*key))as f:
        x=f['events'];values=f['packed'];offset=f['offset']
    y=r['y'];code=r['code'];target=r['target'];R=r['R'];n=r['n'];C=len(target)
    y0=y.reshape(C,-1);c0=code.reshape(C,-1)
    blocks=z['banks'];idx={tuple(np.flatnonzero(a)):j for j,a in enumerate(blocks)}
    curves=[];aucs=[];sizes=blocks.sum(1)
    # Each distinct support is trained once; retain one mean per held fold.
    for a,b,t in zip(offset,offset[1:],blocks):
        u=values[:,a:b]
        trials=hits(u,c0[t],target[t],n)
        curves.append(trials.mean(1))
        aucs.append(auc(y0[t].ravel(),u))
    curves=np.array(curves);aucs=np.array(aucs)
    ac=[];pr=[]
    for u,ev,group in zip(x,z['event'],z['block']):
        t=np.array([idx[tuple(np.flatnonzero(group==j))] for j in range(5)])
        assert sizes[t].sum()==C
        a=np.mean([auc(y[ev==j],u[:,ev==j])for j in range(5)],0)
        b=aucs[t].mean(0)
        ac.append(np.stack([a,b]))
        v=hits(u,code,target,n).mean(1)
        d=np.tensordot(sizes[t]/C,curves[t],axes=(0,0))
        pr.append(np.stack([v,d]))
    ac=np.stack(ac);pr=np.stack(pr)
    W=z['weights']
    if W.any():
        group_auc=W[:,0]@aucs
        grouped=np.tensordot(W[:,1],curves,axes=(0,0))
        w=(W[:,1]/sizes)@blocks
        np.testing.assert_allclose(w,1./C,rtol=0,atol=1e-14)
    else:
        group_auc=ac[:,1].mean(0);grouped=pr[:,1].mean(0)
    assert ac.shape==(REPS,2,2)and pr.shape==(REPS,2,2,R)
    assert np.isfinite(pr).all()and np.isfinite(ac).all()
    a=np.stack([ac,pr[...,0],pr.mean(-1),pr[...,-1]],axis=-1)
    ref=np.stack([group_auc,grouped[:,0],grouped.mean(-1),grouped[:,-1]],axis=-1)
    save(path(READ,*key),metrics=END,arms=ARMS,models=KINDS,per_draw=a,curve=pr,reference=ref,
         reference_curve=grouped,exact=int(W.any()))
    return a,ref


def selection(g,r,t):
    N=len(r)
    # r is the matched-plan mean (N x arm x model x metric).
    # t is the grouped benchmark, integrated exactly for the small designs.
    scores=[r[:,0,:,0],t[:,:,0],t[:,:,2]]
    w=[];rows=[];flags=[]
    for name,obs in zip(['event_auc','command_auc','command_prefix'],scores):
        evals=[];choice=[]
        for i in range(N):
            utility=np.delete(obs,i,axis=0).mean(0)
            best=utility==utility.max()
            z=best/best.sum()
            choice.append(z)
            evals.append(z@t[i])
        weight=np.stack(choice)
        w.append(weight);out=np.stack(evals)
        rows.append(dict(dataset=g,criterion=name,people=N,rg=weight[:,0].sum(),xdw=weight[:,1].sum(),
                  tied=int((weight[:,0]==.5).sum()),**dict(zip(END,out.mean(0)))))
    gap=np.sum((w[2]-w[0])[:,:,None]*t,axis=1)
    flags.append(dict(dataset=g,people=N,event_vs_group_auc=np.sum(w[0][:,0]!=w[1][:,0]),
              event_vs_group_prefix=np.sum(w[0][:,0]!=w[2][:,0]),group_auc_vs_group_prefix=np.sum(w[1][:,0]!=w[2][:,0]),
              **dict(zip(END,gap.mean(0)))))
    return rows,flags


def main():
    verify()
    all_scores={u:per_session(u)for u in sessions()}
    prim={689:[],690:[]};summary=[];ranks=[];actions=[];units=[];traces=[]
    for g,N in SETS.items():
        people=[];gold=[]
        for i in range(1,N+1):
            a,b=zip(*[v for k,v in all_scores.items()if k[:2]==(g,i)])
            people.append(np.mean(a,0));gold.append(np.mean(b,0))
        x=np.stack(people);ref=np.stack(gold)
        assert x.shape==(N,REPS,2,2,len(END))and ref.shape==(N,2,len(END))
        a,b=selection(g,x.mean(1),ref)
        actions.extend(a);ranks.extend(b)
        for m,h in enumerate(KINDS):
            for j,metric in enumerate(END):
                v=x[:,:,:,m,j]
                delta=v[:,:,0]-v[:,:,1]
                byseed=delta.mean(0);byperson=delta.mean(1)
                event=v[:,:,0].mean();command=v[:,:,1].mean();standard=ref[:,m,j].mean()
                details=dict(dataset=g,model=h,metric=metric,people=N,event=event,command=command,
                  reference=standard,reference_exact=int(g!='008-2014'),difference=delta.mean(),
                  event_minus_reference=event-standard,command_mc_gap=command-standard,
                  plan_min=byseed.min(),plan_max=byseed.max(),plan_sd=byseed.std(ddof=1),
                  plan_mean_se=byseed.std(ddof=1)/np.sqrt(REPS),positive_plans=int(sum(byseed>0)))
                summary.append(details)
                if metric in ('auc','prefix'):
                    k=689 if metric=='auc'else 690
                    prim[k].append(dict(dataset=g,model=h,event=event,command=command,**stats(byperson,k)))
                for rep,u in enumerate(byseed):
                    units.append(dict(dataset=g,model=h,metric=metric,draw=rep,delta=u))
    for k in prim:
        assert len(prim[k])==6
        finish(k,prim[k])
        print(pd.read_csv(ROOT/f'results/S{k}/primary.csv').round(6).to_string(index=False))
    for g in SETS:
        per={}
        for key in sessions():
            if key[0]!=g:continue
            with np.load(path(READ,*key))as z:
                v=np.stack([*z['curve'].mean(0),z['reference_curve']])
                per.setdefault(v.shape[-1],[]).append(v)
        for R,scores in per.items():
            for k,v in zip(['event','command','reference'],np.mean(scores,0)):
                for h,t in zip(KINDS,v):
                    traces.extend(dict(dataset=g,model=h,arm=k,repetitions=R,sessions=len(scores),
                                       prefix=j+1,accuracy=u)for j,u in enumerate(t))
    tab(689,'spread',[a for a in summary if a['metric']=='auc'])
    tab(690,'spread',[a for a in summary if a['metric']!='auc'])
    tab(690,'curves',traces);tab(690,'selection',actions);tab(690,'discordance',ranks)
    pd.DataFrame(units).to_csv(READ/'draws.csv',index=False)


if __name__=='__main__':main()
