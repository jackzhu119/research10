"""S713/714. Forward assessment on disjoint acquisition blocks, after hashes.
All predictions belong to a single fit at a time. No pooled cross-model ROC.
"""
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from forward_design import (NREP,NF,GROUPS,ALL,ARMS,ROSTER,NAMES,BASE,ROOT,DIR,SCORES,save,tab,digest,
       path,table,verify,verify_inputs,identity,inputs)
from forward_refit import fingerprint,KINDS,local
from count_ledger import Ledger,pairs,rate
from repeated_slots import combined,order
from impact_value import stats,finish

OUT=BASE/'s713forward'
EPS=1.e-12


def twice(y,x):
    """Cross-check sorted integer wins and ties against rank sums."""
    pos=y.sum()
    assert 0<pos<len(y)and np.isfinite(x).all()
    r=pairs(y,x,np.zeros(len(y),int))
    check=2*rankdata(x,method='average')[y>0].sum()-pos*(pos+1)
    assert r[0]==pos*(len(y)-pos)and check==2*r[1]+r[2]
    return int(check)


def dual(y,x,q):
    z=np.zeros(len(y),int)
    count=pairs(y,q,z)
    tie=pairs(y,x,q)
    assert tie[0]==count[2]
    a=twice(y,combined(q,x))
    assert a==2*(count[1]+tie[1])+tie[2]
    return a


def auc(y,x):
    num=twice(y,x)
    return num/(2*y.sum()*(len(y)-y.sum()))


def check(job):
    g,i,v=job
    a=inputs(job)
    n,k,R,x,y,r,forward,t=a
    with np.load(path(job))as d:
        assert d['fingerprint'].item()==identity(a)
        np.testing.assert_array_equal(d['train'],y)
        planned=d['fold']
    with np.load(path(job,SCORES))as d:
        assert d['token'].item()==fingerprint(job)
        ids=d['ids'];offset=d['offset']
        kinds=d['kinds'].tolist()
        assert kinds==(KINDS if g in NAMES else local.KINDS)
        early=d['validation'];later=d['future'];full=d['full']
    assert len(t)==len(forward)and len(y)==len(x)
    assert later.shape==(len(offset)-1,2,len(t))and full.shape==(2,len(t))
    assert early.shape==(2,offset[-1])and set(ids.ravel())==set(range(len(later)))
    assert ids.shape==(NREP,3,NF)
    # Recover the map from the independently stored plan and verify every reuse.
    held=[None]*len(later)
    for w,u,b in np.ndindex(ids.shape):
        j=ids[w,u,b];test=planned[w,u]==b
        if held[j]is None:held[j]=test
        else:np.testing.assert_array_equal(held[j],test)
    assert len({np.packbits(h).tobytes()for h in held})==len(held)
    by_cycle=np.arange(len(y))//n
    # Forward commands present no partial roles to an observer. A new cycle
    # count starts at k of n independently of all historical training rows.
    fc=np.arange(len(t))//n
    assert (np.bincount(fc,weights=t)==k).all()
    future_q=np.full(len(t),k/n)
    assert auc(t,future_q)==.5
    future_bin=np.zeros(len(t),int)
    val=[];risk=[];ff=[];ranking=[];nn=[];exposed=[]
    for j,mask in enumerate(held):
        qy=y[mask];P=qy.sum();M=len(qy)-P
        assert min(P,M)>0 and offset[j+1]-offset[j]==len(qy)
        # Only the complementary training roles enter the remaining count.
        r0=k-np.bincount(by_cycle[~mask&(y==1)],minlength=len(y)//n)
        s0=n-k-np.bincount(by_cycle[~mask&(y==0)],minlength=len(y)//n)
        r1=r0[by_cycle[mask]];s1=s0[by_cycle[mask]]
        assert (r1+s1>0).all()and min(r1.min(),s1.min())>=0
        q=order(r1,r1+s1)
        risk.append(auc(qy,q))
        exposed.append(int(((r1==0)|(s1==0)).sum()))
        nn.append([len(qy),int(P),int(M)])
        a=early[:,offset[j]:offset[j+1]]
        b=later[j]
        v0=[];v1=[];v2=[]
        for u in range(2):
            v0.append(auc(qy,a[u]))
            v1.append(dual(qy,a[u],q)/(2*P*M))
            forward_num=twice(t,b[u])
            assert forward_num==dual(t,b[u],future_bin)
            v2.append(forward_num/(2*t.sum()*(len(t)-t.sum())))
        val.append(v0);ranking.append(v1);ff.append(v2)
    va=np.array(val)[ids];priority=np.array(ranking)[ids]
    future=np.array(ff)[ids]
    sizes=np.array(nn)[ids];quota=np.array(risk)[ids];forced=np.array(exposed)[ids]
    assert np.array_equal(sizes,np.broadcast_to(sizes[:,2:3],sizes.shape))
    assert (quota[:,1:]==.5).all()and not forced[:,1:].any()
    np.testing.assert_array_equal(va[:,1:],priority[:,1:])
    assert np.isfinite(np.stack([va,future,priority])).all()
    target=np.array([auc(t,z)for z in full])
    save(path(job,OUT),V=va,Q=priority,T=future,full=target,sizes=sizes,risk=quota,
         forced=forced,heads=kinds,arms=ARMS)
    return dict(dataset=g,records=1,histories=len(y),future=len(t),planned_folds=ids.size,
                unique=len(held),unique_T=2*len(held),fitted=2*(len(held)+1),
                future_rank_equal=2*len(held),grouped_equal=2*ids[:,1:].size)


def build():
    verify_inputs();verify();verify(SCORES)
    with ProcessPoolExecutor(4)as pool:d=pd.DataFrame(pool.map(check,ALL))
    assert d.fitted.sum()==pd.read_csv(ROOT/'results/S713/validation.csv').fits.sum()
    t=d.groupby('dataset').sum().reset_index()
    tab(713,'test_checks',t)
    tab(713,'forward_seal',table(OUT))
    print(t.sum(numeric_only=True).to_dict())


def win(x):
    z=x[1]-x[0]
    return 1. if z>EPS else 0. if z< -EPS else .5


def read(job):
    g,i,v=job
    with np.load(path(job,OUT))as f:
        lev=f['V'];q=f['Q'];fr=f['T'];t=f['full']
        risk=f['risk'];names=f['heads'].tolist()
    # First equal folds and plans, then summaries per visit. Never concatenate
    # scores across fitting procedures, participants or time.
    V=lev.mean((0,2));Q=q.mean((0,2));T=fr.mean((0,2))
    diff=V-T;ae=np.abs(diff)
    assert np.allclose((V[0]-V[2]),(T[0]-T[2])+(diff[0]-diff[2]),rtol=0,atol=1.e-15)
    keys=dict(dataset=g,subject=i,visit=v)
    effects=[];utility=[]
    for h,name in enumerate(names):
        for j,a in enumerate(ARMS):
            draws=(lev[:,j,:,h]-fr[:,j,:,h]).mean(1)
            effects.append(dict(**keys,model=name,arm=a,
                    historical=V[j,h],future=T[j,h],full=t[h],error=diff[j,h],absolute=ae[j,h],
                    per_draw_absolute=abs(draws).mean(),sd_gap=draws.std(ddof=1),
                    count_only=risk[:,j].mean(),positive_control=Q[j,h],
                    added=Q[j,h]-V[j,h],control_error=Q[j,h]-T[j,h]))
    for j,a in enumerate(ARMS):
        for regime,pairs0 in [('neither',[(0,0)]),('both',[(1,1)]),('one',[(1,0),(0,1)]),
                               ('only_0',[(1,0)]),('only_1',[(0,1)])]:
            subset=[]
            for s0,s1 in pairs0:
                b=np.where([s0,s1],Q[j],V[j])
                g1=win(b);choice=np.array([1-g1,g1])
                chosen=choice@t
                subset.append(dict(choose_second=g1,reported=choice@b,selected=chosen,
                      best=max(t),regret=max(t)-chosen,exposed_win=choice@[s0,s1],
                      tied=float(g1==.5),winner_credit=choice@[1-win(t),win(t)]))
            utility.append(dict(**keys,arm=a,access=regime,
                   **{k:np.mean([z[k]for z in subset])for k in subset[0]}))
    return effects,utility


def unit(d,extra=()):
    return d.drop(columns=['visit']).groupby(['dataset','subject',*extra],as_index=False).mean(numeric_only=True)


def exposure(g,key,name,seed):
    d=stats(key.to_numpy(),seed)
    return dict(dataset=g,contrast=name,**d)


def summarize():
    assert table(OUT)==pd.read_csv(ROOT/'results/S713/forward_seal.csv').to_dict('records')
    data,choice=[],[]
    for job in ALL:
        a,b=read(job);data+=a;choice+=b
    e=unit(pd.DataFrame(data),['model','arm'])
    u=unit(pd.DataFrame(choice),['access','arm'])
    tab(713,'levels',e.groupby(['dataset','model','arm']).mean(numeric_only=True).drop(columns='subject').reset_index())
    tab(714,'selection',u.groupby(['dataset','access','arm']).mean(numeric_only=True).drop(columns='subject').reset_index())
    p=[];q=[];sec=[];reg=[];split=[]
    for g in GROUPS:
        a=e[e.dataset==g]
        arms=a.groupby(['subject','arm']).mean(numeric_only=True).reset_index()
        x,y,z=[arms[arms.arm==k].set_index('subject').sort_index()for k in ARMS]
        assert len(x)==len(y)==len(z)==len(ROSTER[g])
        assert list(x.index)==list(z.index)==list(ROSTER[g])
        p.extend([exposure(g,x.error-z.error,'signed_gap',713),
                  exposure(g,x.absolute-z.absolute,'absolute_gap',713)])
        q.append(exposure(g,x.added,'explicit_prior',714))
        for arm,values in [('event',x),('round',y)]:
            for field in ('historical','future','error','absolute','per_draw_absolute'):
                sec.append(exposure(g,values[field]-z[field],arm+'_minus_command_'+field,713))
        for name,r in a.groupby('model'):
            b,c=[r[r.arm==k].set_index('subject')for k in ['event','command']]
            for field in ('error','absolute','historical','future','added'):
                split.append(dict(model=name,**exposure(g,b[field]-c[field],'event_minus_command_'+field,713)))
        for mode in ('neither','both','one','only_0','only_1'):
            a0=u[(u.dataset==g)&(u.access==mode)]
            b,c=[a0[a0.arm==k].set_index('subject')for k in ['event','command']]
            z0=c.selected-b.selected
            assert np.allclose(b.regret-c.regret,z0,atol=1e-14,rtol=0)
            if mode=='one':q.append(exposure(g,z0,'one_exposed_command_advantage',714))
            reg.append(dict(access=mode,event_selected=b.selected.mean(),command_selected=c.selected.mean(),
                 **exposure(g,z0,'command_minus_event',714)))
    assert len(p)==len(q)==12
    finish(713,p);finish(714,q)
    tab(713,'decomposition',sec)
    tab(713,'by_model',split)
    tab(714,'choice',reg)
    print(pd.read_csv(ROOT/'results/S713/primary.csv')[['dataset','contrast','mean','better','worse','holm']].to_string(index=False))
    print(pd.read_csv(ROOT/'results/S714/primary.csv')[['dataset','contrast','mean','better','worse','holm']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='verify':build()
    elif sys.argv[1]=='summary':summarize()
    else:raise ValueError('Use verify or summary')
