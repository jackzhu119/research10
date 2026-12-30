"""S699. Audit a deliberately exposed repeating-key score on S694 folds.
No results from an EEG program needed for the design stage.
"""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from grenoble import (NATIVE,SPLITS,FITTED,DRAWS,ARMS,SETS,record,path,save,receipt,verify,
        sessions,main_cohort,BASE,ROOT,tab)
from grenoble_auc import adjust,types,subset,stats,KINDS,checked
from grenoble_design import confirm
from repeated_slots import expected,lookup,order,combined,keys
from count_ledger import pairs,rate

LOOK=BASE/'s699keys'
JOIN=BASE/'s699joint'
FIELDS=['events','covered','conflict','unanimous_error','position_auc','blockslot_auc','coverage']
EXTRA=['expected_coverage','expected_auc']
MODEL=['eeg','joint']
project=lru_cache(None)(expected)


def area(y,x):
    return rate(pairs(y,x,np.zeros(len(y),int)))


def bins_for_fold(y,f,b,c,key,device,mode,test):
    """Only training roles enter the predictor. Assessment after ranking."""
    masked=np.where(test,-1,y)
    a,d,s=lookup(masked,key,12,2)
    p=order(a,d)
    a0,d0,_=lookup(masked,c,12,2)
    reference=order(a0,d0)
    hold=y[test];seen=s>0
    conflict=seen&(a>0)&(a<d)
    wrong=seen&~conflict&(a!=hold*d)
    out=[len(hold),sum(seen),sum(conflict),sum(wrong),area(hold,reference),area(hold,p),seen.mean()]
    if mode=='block':assert p.max()==0 and not seen.any()and out[5]==.5
    if device!='dry':
        assert not (wrong|conflict).any()
        # Stable roles. Ties solely when neither key has training support.
        frac=[np.mean(~seen[hold==j])for j in (1,0)]
        assert abs(out[5]-(1-.5*frac[0]*frac[1]))<1.e-14
        pos=int(hold.sum())
        out.extend(map(float,project(12,5,12,2,pos,len(hold)-pos,mode)))
    return p,out


def pairs_for(key):
    g,i=key
    r=record(NATIVE,*key,skip=['x']);y=r['y'];b=r['block'];c=r['code']
    q=record(SPLITS,*key)['fold']
    assert (np.sort(c.reshape(-1,12))==np.arange(12)).all()
    by=keys(b,c)
    if g!='dry':
        assert (np.bincount(by)==5).all()and (np.bincount(by,weights=y)%5==0).all()
    p=np.full(q.shape,-1,dtype=int)
    a=np.full((DRAWS,3,5,len(FIELDS)+(0 if g=='dry'else len(EXTRA))),np.nan)
    for j,plan in enumerate(q):
        for u,(f,mode)in enumerate(zip(plan,ARMS)):
            for k in range(5):
                te=f==k
                p[j,u,te],a[j,u,k]=bins_for_fold(y,f,b,c,by,g,mode,te)
    assert (p>=0).all()and np.isfinite(a).all()
    save(path(LOOK,*key),bins=p,audit=a)
    return a


def design(out):
    support=[];expected_=[]
    for g in SETS:
        for scope in types(g):
            people=subset(out,g,scope)
            a=np.stack([out[k]for k in people])
            for u,mode in enumerate(ARMS):
                d=dict(dataset=g,scope=scope,mode=mode,people=len(people),plans=len(people)*DRAWS)
                z=a[:,:,u]
                counts=dict(zip(FIELDS[:4],z[:,:,:,:4].sum((0,1,2)).astype(int)))
                means=dict(zip(FIELDS[4:],z[:,:,:,4:7].mean((0,1,2))))
                support.append(dict(**d,**counts,**means))
                if g!='dry':
                    assert np.ptp(z[:,:,:,7:],axis=(0,1)).max()==0
                    expected_.append(dict(**d,**means,**dict(zip(EXTRA,z[:,:,:,7:].mean((0,1,2))))))
    tab(699,'support',support);tab(699,'forecast',expected_);tab(699,'keys',[receipt(LOOK)])
    print(pd.DataFrame(support).to_string(index=False))


def joint_for(key):
    g,i=key
    y=record(NATIVE,*key,skip=['x'])['y']
    q=record(SPLITS,*key)['fold']
    x=record(FITTED,*key)['scores']
    h=record(LOOK,*key)
    v=np.full((DRAWS,3,2,5,2),np.nan)
    for j,plan in enumerate(q):
        for u,f in enumerate(plan):
            for k in range(5):
                t=f==k
                p=h['bins'][j,u,t]
                for m in range(2):
                    z=x[j,u,m,t];mix=combined(p,z)
                    v[j,u,m,k]=area(y[t],z),area(y[t],mix)
                    if u==2:
                        assert v[j,u,m,k,0]==v[j,u,m,k,1]
    assert np.isfinite(v).all()
    from grenoble_auc import AUDIT
    np.testing.assert_array_equal(v[...,0],record(AUDIT,*key)['fold_auc'])
    save(path(JOIN,*key),values=v)
    return v.mean((0,3)),h['audit'][...,5].mean((0,2))


def joint(out):
    lines=[]
    for g in SETS:
        for scope in types(g):
            who=subset(out,g,scope)
            a=np.stack([out[k][0]for k in who])
            z=np.stack([out[k][1]for k in who])
            for u,mode in enumerate(ARMS):
                for j,head in enumerate(KINDS):
                    e,m=a[:,u,j].mean(0)
                    lines.append(dict(dataset=g,scope=scope,mode=mode,head=head,
                               people=len(who),lookup=z[:,u].mean(),eeg=e,joint=m,
                               gain=m-e,change_from_block=m-a[:,2,j,1].mean()))
    tab(699,'joint',lines);tab(699,'scores',[receipt(JOIN)])
    print(pd.DataFrame(lines).to_string(index=False))


def main(mode):
    if mode=='design':confirm()
    elif mode=='joint':checked();verify(LOOK,699,'keys')
    else:raise ValueError(mode)
    items=sessions()
    with ProcessPoolExecutor(4)as pool:
        a=dict(zip(items,pool.map(pairs_for if mode=='design'else joint_for,items)))
    if mode=='design':design(a)
    else:joint(a)


if __name__=='__main__':main(sys.argv[1])
