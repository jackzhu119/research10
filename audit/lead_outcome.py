"""S717. Read forward outcomes only after choices are fixed."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from lead_choice import (fr,PLAN,VOTE,CHOICE,ASSESS,JOBS,PANELS,GIP,DRAWS,
                        SCHEMES,save,path,tab,check,seal,locked,auc,head,moments,margin,masks)
from forward_command import design,exact_choice
from impact_value import stats,finish


def task(job,n,k,R,t):
    if job[0]not in GIP:return design(job,n,k,R,t)
    raw=fr.record(fr.NATIVE,*job[:2],skip=['x'])
    c=raw['code'][raw['block']>=6]
    a=masks(c,n).reshape(6,n*R,36).astype(int)
    verify=(a==t.reshape(6,-1,1)).all(1)
    assert (verify.sum(1)==1).all()
    y=verify.argmax(1)
    np.testing.assert_array_equal(a[np.arange(6),:,y].ravel(),t)
    assert (a.reshape(-1,n,36).sum(1)==k).all()
    return a,y,0


def test(job):
    state,_,ps=locked(job)
    n,k,R,x,y,r,b,t=state
    a,truth,aliases=task(job,n,k,R,t)
    models=[];aucs=[];credits=[];ties=0;disagree=0
    for p,q in ps:
        w,c=head(moments(x[:,p]-x[:,q],y))
        obs=b[:,p]-b[:,q]
        val=margin((w,c),obs)
        assert np.isfinite(val).all()
        credit,delta,tie=exact_choice(a,val,truth,n,k)
        models.append(np.r_[w,c]);aucs.append(auc(t,val))
        credits.append(credit);ties+=tie;disagree+=delta
    save(path(job,ASSESS),weights=np.stack(models),auc=aucs,correct=np.stack(credits),pairs=ps,answer=truth)
    return dict(dataset=job[0],histories=1,commands=len(truth),flashes=len(t),full_fits=len(ps),
                targets_with_alias=aliases,ties=ties,prefix_checks=len(ps)*len(truth)*R,disagree=disagree)


def build():
    for folder in (PLAN,VOTE,CHOICE):check(folder)
    with ProcessPoolExecutor(4)as pool:t=pd.DataFrame(pool.map(test,JOBS))
    assert t.commands.sum()==6666 and t.full_fits.sum()==9480
    tab(717,'validation',t.groupby('dataset').sum().reset_index())
    tab(717,'assessment_seal',seal(ASSESS))
    print(t.sum(numeric_only=True).to_dict(),flush=True)


def values(job):
    g,i,v=job
    with np.load(path(job,CHOICE))as a:
        W=a['policy']
        assert list(a['scheme'])==list(SCHEMES)and list(a['draws'])==list(DRAWS)
    with np.load(path(job,ASSESS))as a:
        y=a['correct'];t=a['auc']
        avg=y[:,:,-1].mean(1)
        order=a['pairs']
    with np.load(path(job,VOTE))as a:
        np.testing.assert_array_equal(order,a['pairs'])
    rows=[]
    for j,v0 in enumerate(DRAWS):
        for k,s in enumerate(SCHEMES):
            w=W[j,k]
            rows.append(dict(dataset=g,subject=i,visit=v,draw=v0,method=s,
                   command=w@avg,auc=w@t,prefix=w@y.mean((1,2)),
                   best=avg.max(),hindsight=avg.max()-w@avg,best_auc=t.max(),
                   agree_command=np.minimum(w,W[j,SCHEMES.index('command')]).sum(),
                   agree_plain=np.minimum(w,W[j,SCHEMES.index('event')]).sum()))
    return rows


def primary():
    for folder in (VOTE,CHOICE,ASSESS):check(folder)
    df=pd.DataFrame([r for job in JOBS for r in values(job)])
    keys=['dataset','draw','method']
    a=df.drop(columns='visit').groupby(keys+['subject']).mean(numeric_only=True).reset_index()
    by_panel=a.groupby(keys).mean(numeric_only=True).drop(columns='subject').reset_index()
    tab(717,'by_panel',by_panel)
    a['panel']=np.where(a.dataset.isin(GIP),'GIPSA',a.dataset)
    u=a.drop(columns='dataset').groupby(['panel','draw','method','subject']).mean(numeric_only=True).reset_index()
    levels=u.drop(columns='subject').groupby(['panel','draw','method']).mean().reset_index()
    tab(717,'levels',levels)
    rows=[];sec=[]
    for (panel,mode),t in u.groupby(['panel','draw']):
        d={m:z.set_index('subject').sort_index()for m,z in t.groupby('method')}
        g=d['standardized']
        for key in ('command','auc','prefix'):
            for h,b in d.items():
                if h=='standardized':continue
                delta=g[key]-b[key]
                assert len(g)==len(b)==len(delta)
                r=stats(delta.to_numpy(),717)
                if mode=='average'and key=='command'and h in ['expose_one','donor_mode']:
                    rows.append(dict(dataset=panel,reference=h,selected=g[key].mean(),comparator=b[key].mean(),**r))
                sec.append(dict(dataset=panel,draw=mode,metric=key,reference=h,**r))
    assert len(rows)==14
    finish(717,rows);tab(717,'comparisons',sec)
    print(pd.DataFrame(rows)[['dataset','reference','n','mean','better','worse','lo','hi']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='compare':primary()
    else:raise ValueError()
