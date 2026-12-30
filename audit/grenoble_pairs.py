"""S695. Compare the same physical pairs and cumulative PC/VR block choices.
No retraining. Pair members never cross fitted models. Mixed-arm choice sums
can cross models, hence are strictly retrospective diagnostics.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from grenoble import (NATIVE,DRAWS,ARMS,SETS,record,path,save,
             sessions,main_cohort,BASE,ROOT,tab)
from grenoble_auc import subset,types,adjust,read,stats,KINDS,checked
from matched_utility import hits
from count_ledger import pairs,rate

OUT=BASE/'s695checks'


def grid(y):
    assert len(y)%12==0 and (y.reshape(-1,12).sum(1)==2).all()
    return np.flatnonzero(y==1).reshape(-1,2,1),np.flatnonzero(y==0).reshape(-1,1,10)


def same_pairs(y,f,x):
    # Dimensions: test protocol, model and physical row. All repetitions
    # have identical target/non-target counts 2/10 so equality of training
    # sizes implies equality of training role counts as well.
    pos,neg=grid(y)
    eligible=f[0,pos]==f[0,neg]
    for z in f[1:]:assert (z[pos]==z[neg]).all()
    twopoints=2*(x[:,:,pos]>x[:,:,neg]).astype(int)+(x[:,:,pos]==x[:,:,neg])
    sz=np.stack([np.bincount(h)[h]for h in f])
    equal_size=(np.ptp(sz,axis=0)==0)
    subset=eligible&equal_size[pos]&equal_size[neg]
    assert (subset==(eligible&equal_size[pos])).all()
    results=[]
    for mask,keep in [(eligible,np.ones(len(y),bool)),(subset,equal_size)]:
        total=int(mask.sum())
        if not total:
            results.append((0,np.full((3,2),np.nan)))
            continue
        z=twopoints[:,:,mask].sum(-1)
        # Independent check by within-(mixed test fold, repetition) ranks.
        # Other protocols hold out the whole repetition, so each of these
        # strata is contained in just one test fold for each protocol.
        groups=(np.arange(len(y))//12*5+f[0])[keep]
        a=np.array([[pairs(y[keep],v[keep],groups)for v in arm]for arm in x])
        assert (a[:,:,0]==total).all()
        np.testing.assert_array_equal(z,2*a[:,:,1]+a[:,:,2])
        results.append((total,z/(2*total)))
    return results


def targets(r):
    b=r['block'];c=r['code'];y=r['y']
    np.testing.assert_array_equal(b,np.arange(720)//60)
    assert (np.sort(c.reshape(-1,12))==np.arange(12)).all()
    selected=np.sort(c[y==1].reshape(12,5,2),axis=-1)
    assert (selected==selected[:,:1]).all()
    assert (selected[:,:,0]<6).all()and (selected[:,:,1]>=6).all()
    target=selected[:,0,0]*6+selected[:,0,1]-6
    np.testing.assert_array_equal(y,(c==target[b]//6)|(c==6+target[b]%6))
    return target


def curves(r,x):
    t=targets(r)
    u=x.reshape(-1,len(r['y']))
    v=hits(u,r['code'],t,12)
    assert v.shape==(len(x)*6,12,5)
    return v.reshape(len(x),3,2,12,5)


def worker(job):
    g,i=job
    r,plan,x=read(job)
    all_=np.zeros((DRAWS,2,3,2))
    sizes=np.zeros((DRAWS,2),int)
    for j,(q,v)in enumerate(zip(plan,x)):
        for k,(n,z)in enumerate(same_pairs(r['y'],q,v)):
            all_[j,k]=z;sizes[j,k]=n
    assert (sizes[:,0]>0).all()and (sizes[:,0]>=sizes[:,1]).all()
    assert (sizes[:,0]<=len(r['y'])//12*20).all()
    assert np.all(np.isfinite(all_).all(axis=(2,3))==(sizes>0))
    choice=curves(r,x)if g!='dry'else np.empty(0)
    save(path(OUT,*job),levels=all_,pairs=sizes,choices=choice)
    return all_,sizes,(choice.mean((0,3))if g!='dry'else None),len(r['y'])//12


def summary(out):
    main=[];supp=[];details=[]
    for g in SETS:
        for cohort in types(g):
            keys=subset(out,g,cohort)
            a=np.array([out[k][0]for k in keys])
            n=np.array([out[k][1]for k in keys])
            total=sum(out[k][3]for k in keys)*DRAWS*20
            supp.append(dict(dataset=g,scope=cohort,people=len(keys),possible_pairs=total,
                   same_fold=n[:,:,0].sum(),same_size=n[:,:,1].sum(),min_support=n[:,:,0].min(),
                   min_size_matched=n[:,:,1].min(),size_supported_plans=int((n[:,:,1]>0).sum()),
                   plans=int(n[:,:,1].size),size_supported_people=int((n[:,:,1].sum(1)>0).sum())))
            for j,kind in enumerate(('same_fold','same_fold_size')):
                keep=n[:,:,j]>0
                nonempty=keep.any(1)
                if not nonempty.any():continue
                # For the descriptive subset only: conditional on a non-empty
                # plan. Each included participant has equal weight.
                m=np.array([v[ok].mean(0)for ok,v in zip(keep,a[:,:,j])if ok.any()])
                assert np.isfinite(m).all()
                for k,model in enumerate(KINDS):
                    q=m[:,:,k]
                    d=dict(dataset=g,model=model,**dict(zip(ARMS,q.mean(0))))
                    v=q[:,0]-q[:,2]
                    if cohort=='primary'and j==0:main.append(dict(**d,**stats(v,695)))
                    else:details.append(dict(**d,scope=cohort,contrast=kind,people=len(v),mean=v.mean()))
    assert len(main)==6
    adjust(main)
    tab(695,'pairs',main);tab(695,'support',supp);tab(695,'sensitivity',details)
    print(pd.DataFrame(main).to_string(index=False))


def application(out):
    ids=range(2,22)
    choices=[];descriptive=[];paired=[];display={}
    for g in ('pc','vr'):
        x=np.array([out[g,i][2]for i in ids])
        assert x.shape==(20,3,2,5)and np.isfinite(x).all()
        display[g]=x[:,0]-x[:,2]
        for k,model in enumerate(KINDS):
            w=x[:,:,k]
            for r in range(5):
                z=w[:,:,r]
                descriptive.append(dict(dataset=g,model=model,prefix=r+1,people=len(x),
                       **dict(zip(ARMS,z.mean(0))),event_minus_block=np.mean(z[:,0]-z[:,2])))
            levels=w.mean(-1)
            diff=levels[:,0]-levels[:,2]
            choices.append(dict(dataset=g,model=model,**dict(zip(ARMS,levels.mean(0))),
                final_event=w[:,0,-1].mean(),final_block=w[:,2,-1].mean(),
                final_diff=np.mean(w[:,0,-1]-w[:,2,-1]),**stats(diff,695)))
    diff=display['vr']-display['pc']
    for k,model in enumerate(KINDS):
        v=diff[:,k]
        paired.append(dict(model=model,people=len(v),mean_prefix_gap=v.mean(),
                    final_gap=v[:,-1].mean(),median_prefix=np.median(v.mean(1)),
                    positive_people=(v.mean(1)>1.e-12).sum(),negative_people=(v.mean(1)<-1.e-12).sum()))
    adjust(choices)
    tab(695,'choices',choices);tab(695,'prefix',descriptive);tab(695,'display',paired)
    print(pd.DataFrame(choices).to_string(index=False))


def main():
    checked()
    jobs=sessions()
    with ProcessPoolExecutor(4)as pool:
        out=dict(zip(jobs,pool.map(worker,jobs)))
    summary(out);application(out)


if __name__=='__main__':main()
