"""S715. Consequences for future 36-option decisions with frozen full fits."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np,pandas as pd
from forward_design import (NREP,NF,GROUPS,ALL,ARMS,ROSTER,NAMES,BASE,ROOT,DIR,SCORES,save,tab,digest,
       path,table,verify,verify_inputs,identity,inputs,SHAPE,native)
from phase_transfer import SRC,check as verified
from forward_evaluation import win,auc,OUT as STUDY
from impact_value import stats,finish
from panel_native import masks

OUT=BASE/'s715choices'
MATCH=dict(Lee='Lee',Eye='eye',Won='won')
SCENARIOS=dict(neither=[(0,0)],both=[(1,1)],one=[(1,0),(0,1)],only_0=[(1,0)],only_1=[(0,1)])


@lru_cache(None)
def layout(g):
    with np.load(SRC/(MATCH[g]+'.npz'))as f:
        return {k:f[k]for k in ['person','phase','position','target','design']}


def design(job,n,k,R,t):
    g,i,v=job
    if g in NAMES:
        data=native.record(NAMES[g],i,2 if g=='Matrix'else 0)
        q=SHAPE[g][1]
        answer=data['target'][-q:]
        code=data['code'][-len(t):]
        a=masks(code,n).reshape(q,R*n,36)
    else:
        z=layout(g)
        h=z['person']==i
        if g=='Lee':h=h&(z['phase']==v)
        use=np.flatnonzero(h)
        use=use[np.lexsort((z['position'][use],z['phase'][use]))]
        idx=z['position'][use]
        np.testing.assert_array_equal(idx,np.arange(len(use)))
        a=z['design'][use];answer=z['target'][use]
    assert len(answer)==SHAPE[g][1]and a.shape==(len(answer),R*n,36)
    assert (a.reshape(-1,n,36).sum(1)==k).all()and np.isin(a,[0,1]).all()
    np.testing.assert_array_equal(a[np.arange(len(a)),:,answer].ravel(),t)
    ident=(a==t.reshape(-1,n*R,1)).all(1)
    assert ident[np.arange(len(answer)),answer].all()
    if g!='Eye':np.testing.assert_array_equal(ident.sum(1),np.ones(len(answer),int))
    assert (a.sum(2)==a.sum(2).flat[0]).all()
    return a.astype(int),answer.astype(int),int((ident.sum(1)>1).sum())


def exact_choice(a,x,answer,n,k):
    """Chronological sum and exact integers using the binary64 denominators.
    Never rely on approximate ordering to award credit to numerical ties.
    """
    C,S,U=a.shape;R=S//n
    b=x.reshape(C,S)
    direct=(b[:,:,None]*a).cumsum(1)[:,n-1::n]
    u=a.transpose(0,2,1)
    ix=np.nonzero(u)[2].reshape(C,U,R*k)
    z=np.take_along_axis(b[:,None,:],ix,axis=2)
    check=z.cumsum(2)[:,:,k-1::k].transpose(0,2,1)
    np.testing.assert_array_equal(direct,check)
    m=np.zeros((C,R,U),bool)
    for j in range(C):
        ratios=[float(v).as_integer_ratio()for v in b[j]]
        common=max(h for _,h in ratios)
        w=np.array([t*(common//h)for t,h in ratios],dtype=object)
        sums=np.cumsum(w[ix[j]],1)[:,k-1::k].T
        m[j]=sums==sums.max(axis=1,keepdims=True)
    delta=m!=(direct==direct.max(axis=2,keepdims=True))
    credit=m[np.arange(C),:,answer]/m.sum(2)
    return credit,int(delta.any(axis=2).sum()),int((m.sum(2)>1).sum())


def mix(v,q,scenario):
    return np.mean([win(np.where([i,j],q,v))for i,j in SCENARIOS[scenario]])


def one(job):
    g,i,v=job
    source=inputs(job)
    n,k,R,x,y,r,forward,t=source
    with np.load(path(job))as z:assert z['fingerprint'].item()==identity(source)
    with np.load(path(job,SCORES))as z:full=z['full']
    a,answer,aliases=design(job,n,k,R,t)
    with np.load(path(job,STUDY))as z:
        ref=z['full'];names=z['heads']
        V=z['V'].mean((0,2));Q=z['Q'].mean((0,2))
    np.testing.assert_array_equal([auc(t,b)for b in full],ref)
    a0,a1=[exact_choice(a,b,answer,n,k)for b in full]
    credit=np.stack([a0[0],a1[0]])
    policy=np.stack([[mix(V[j],Q[j],m)for m in SCENARIOS]for j in range(3)])
    assert np.all(policy[1:]==policy[1:,0,None])
    save(path(job,OUT),full=credit,selector=policy,access=list(SCENARIOS),heads=names,
        target=answer,assessment=ref,arms=ARMS)
    return dict(dataset=g,histories=1,commands=len(answer),role_checks=len(t),target_alias=aliases,prefixes=2*credit[0].size,
                ties=a0[2]+a1[2],float_discrepancies=a0[1]+a1[1])


def stage():
    verify_inputs();verify();verify(SCORES)
    assert table(STUDY)==pd.read_csv(ROOT/'results/S713/forward_seal.csv').to_dict('records')
    for g in MATCH.values():verified(SRC/f'{g}.npz',648,'panel',g)
    with ProcessPoolExecutor(4)as pool:d=pd.DataFrame(pool.map(one,ALL))
    t=d.groupby('dataset').sum().reset_index()
    assert t.commands.sum()==6426 and t.role_checks.sum()==550560
    tab(715,'checks',t);tab(715,'seal',table(OUT))
    print(t.sum(numeric_only=True).to_dict(),flush=True)


def read(job):
    g,i,v=job
    with np.load(path(job,OUT))as z:
        scores=z['full'];w=z['selector'];flash=z['assessment'];names=z['heads']
        assert z['access'].tolist()==list(SCENARIOS)
    base=dict(dataset=g,subject=i,visit=v)
    models=[]
    for j,m in enumerate(names):
        models.append(dict(**base,model=m,auc=flash[j],command=scores[j,:,-1].mean(),
                        prefix=scores[j].mean(),first=scores[j,:,0].mean()))
    cases=[]
    for j,m in enumerate(SCENARIOS):
        v0=w[:,j]
        z=scores[0]+v0[:,None,None]*(scores[1]-scores[0])
        last=z[:,:,-1];d=last[2]-last[0]
        outcome=flash[0]+v0*(flash[1]-flash[0])
        cases.append(dict(**base,access=m,regrouped=outcome[2],ordinary=outcome[0],
              event=last[0].mean(),command=last[2].mean(),whole_round=last[1].mean(),
              advantage=d.mean(),prefix=(z[2]-z[0]).mean(),
              gained=d[d>0].sum(),lost=-d[d<0].sum(),number=len(d),event_second=v0[0],command_second=v0[2]))
    return models,cases


def main():
    assert table(OUT)==pd.read_csv(ROOT/'results/S715/seal.csv').to_dict('records')
    models=[];events=[]
    for job in ALL:
        d,e=read(job);models+=d;events+=e
    z=pd.DataFrame(events)
    r=pd.DataFrame(models)
    m=r.groupby(['dataset','model','subject']).mean(numeric_only=True).reset_index()
    tab(715,'models',m.groupby(['dataset','model']).mean(numeric_only=True).drop(columns=['subject','visit']).reset_index())
    audit=pd.read_csv(ROOT/'results/S714/choice.csv').set_index(['dataset','access'])
    primary=[];levels=[]
    for (g,s),block in z.groupby(['dataset','access']):
        person=block.groupby('subject').mean(numeric_only=True)
        assert list(person.index)==list(ROSTER[g])
        for code,key in [('regrouped','command_selected'),('ordinary','event_selected')]:
            assert abs(person[code].mean()-audit.loc[(g,s),key])<1.e-11
        d=stats(person.advantage.to_numpy(),715)
        if s in ('one','neither'):primary.append(dict(dataset=g,access=s,**d))
        levels.append(dict(dataset=g,access=s,event=person.event.mean(),command=person.command.mean(),
                    round=person.whole_round.mean(),prefix_advantage=person.prefix.mean(),
                    commands=int(block.number.sum()),gained=block.gained.sum(),lost=block.lost.sum(),**d))
    assert len(primary)==12
    finish(715,primary);tab(715,'choices',levels)
    print(pd.DataFrame(levels).query('access=="one"')[['dataset','event','command','mean','gained','lost']].to_string(index=False))


if __name__=='__main__':stage();main()
