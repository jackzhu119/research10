"""S588. Matched reallocation of fixed scores, not a new EEG acquisition.

Per every sequence and every command, the two positive and ten negative
scores are kept exactly. The same random orders within role, and the same
random column for the two new mappings, are used in each draw. Assignment
of the 35 other names is irrelevant to top-one credit. The actual recorded
choices are reported separately; only the randomized arms identify the
geometry contrast under this artificial role-exchange intervention.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from speller_layout import base,verify
from openbmi_table import instruction,codebook,JOBS,OB,ROOT,BASE,tab,name
from speller_blind import OUT,seal
from speller_audit import top
from rest_compare import assess,holm
from typing_effects import data
from typing_personal import OUT as PREVIOUS
from rotation_decomposition import save

N=256
WHERE=BASE/'s588out'
NAMES=['recorded','same_cell','fresh_old','fresh_new']
BUDGETS=[1,5]


def sources():
    assert seal()==pd.read_csv(ROOT/'results/S585/blind.csv').iloc[0].to_dict()
    A=codebook();y=instruction('test')
    for p,v in JOBS:
        if p<=2:continue
        f=name(OB,p,v,'test')
        s=np.load(OUT/f)['shrink32']
        yield 'Lee',p,v,s,np.broadcast_to(A,(36,60,36)),y
    with np.load(PREVIOUS/'rc.npz')as d:
        for j,r in enumerate(data('rc')):
            key=f'{j}_own_same_mode_'
            x=d[key+'event'].reshape(10,-1)
            a=r.mask.astype(int)
            end=np.einsum('ijk,ij->ik',a,x)/20
            np.testing.assert_allclose(end,d[key+'scores'],atol=1.e-12)
            assert x.shape==(10,120)
            yield 'RC',int(r.person),int(r.prompt),x[:,:60],a[:,:60],r.label


def score(x,a,y,check=False):
    """Compute each prefix. Single common 60 by 36 layout, 1 target per row."""
    n=len(x);i=np.arange(n)
    v=x.reshape(n,5,12,1)
    # Accumulate at equal exposure. No fitted intercept.
    m=np.matmul(x.reshape(n,5,1,12),a.reshape(5,12,36)).reshape(n,5,36)
    ready=m.cumsum(1)
    if check:
        np.testing.assert_allclose(ready[:,-1],x@a,atol=1.e-10)
        np.testing.assert_allclose(m.sum(2),6*x.reshape(n,5,12).sum(2),atol=1.e-10)
    return np.stack([top(ready[:,k-1],y)for k in BUDGETS],axis=1),m[i,:,y]


def allocate(p,n,a,y,validate=False):
    ids=np.arange(len(y))
    z=a[:,y].T.reshape(len(y),5,12)
    assert (z.sum(2)==2).all()
    x=np.empty(z.shape)
    x[z==1]=p.ravel()
    x[z==0]=n.ravel()
    if validate:
        # Reconstruct the ordered pairs of role vectors, not just the total positive scores.
        np.testing.assert_array_equal(x[z==1].reshape(p.shape),p)
        np.testing.assert_array_equal(x[z==0].reshape(n.shape),n)
    credit,h=score(x.reshape(len(y),60),a,y,validate)
    np.testing.assert_allclose(h,p.sum(2),atol=1.e-10)
    return credit


def one(x,a,target,new,seed,validate=False):
    assert a.shape==(60,36)and np.all(a.sum(1)==6)and np.all(a.reshape(5,12,36).sum(1)==2)
    r=np.random.default_rng(seed)
    y=np.full(N,target,int)
    fresh=r.integers(0,36,N)
    observed,t=score(x[None,:],a,y[:1],validate)
    role=a[:,target].astype(bool)
    def mix(h,count):
        w=x[h].reshape(5,count)
        return r.permuted(np.broadcast_to(w,(N,5,count)),axis=2)
    pos=mix(role,2);neg=mix(~role,10)
    res=[np.broadcast_to(observed,(N,2))]
    for panel,label in [(a,y),(a,fresh),(new,fresh)]:
        res.append(allocate(pos,neg,panel,label,validate))
    if validate:
        np.testing.assert_allclose(t,x[role].reshape(1,5,2).sum(2),atol=1.e-11)
        np.testing.assert_allclose(t,pos.sum(2)[:1],atol=1.e-11)
        np.testing.assert_allclose(allocate(np.zeros_like(pos),np.zeros_like(neg),new,fresh),1/36)
        np.testing.assert_allclose(allocate(np.ones_like(pos),np.zeros_like(neg),new,fresh),1.)
    return np.stack(res,axis=-1)


def batch(job):
    ds,p,v,x,g,y=job
    new=base();verify(new)
    seed=(588,0 if ds=='Lee'else 1,p,v)
    ans=np.array([one(xx,a,i,new,seed+(j,),j==0)for j,(xx,a,i)in enumerate(zip(x,g,y))])
    assert ans.shape==(len(x),N,2,4)
    file=WHERE/f'{ds}-{p}-{v}.npz'
    save(file,credit=ans)
    return ds,p,v,ans


def report(replays):
    summaries=[];contrasts=[];people=[]
    for ds,n,number in [('Lee',52,3744),('RC',11,220)]:
        work=[(p,v,r)for d,p,v,r in replays if d==ds]
        assert len(set((p,v)for p,v,r in work))==2*n
        assert len(set(p for p,v,r in work))==n
        assert sum(len(r)for p,v,r in work)==number
        score=np.stack([np.vstack([r for q,v,r in work if p==q]).mean(0)
                      for p in sorted(set(q for q,v,r in work))])
        for j,k in enumerate(BUDGETS):
            b=score[:,:,j]
            levels=b.mean(axis=(0,1))
            if ds=='Lee':
                a=pd.read_csv(ROOT/'results/S585/commands.csv')
                check=a[(a['head']=='shrink32')&(a.model=='personal')&(a.seq==k)].EEG.item()
            else:
                a=pd.read_csv(ROOT/'results/S506/scores.csv')
                check=a[(a['mode']=='rc')&(a.regime=='own_same_mode')&(a.dose==str(k))].wave.item()
            np.testing.assert_allclose(levels[0],check,rtol=1.e-10)
            info=dict(dataset=ds,sequences=k)
            summaries.append(dict(**info,n=n,commands=number,randomizations=N,
                            **dict(zip(NAMES,levels))))
            for i,t in enumerate(b.mean(1)):people.append(dict(**info,i=i,**dict(zip(NAMES,t))))
            for c,r in [(3,2),(2,1),(1,0)]:
                d=b[:,:,c]-b[:,:,r]
                contrasts.append(dict(**info,method=NAMES[c],reference=NAMES[r],
                    mc_se=d.mean(0).std(ddof=1)/np.sqrt(N),**assess(d.mean(1),588)))
    pd.DataFrame(people).to_csv(WHERE/'persons.csv',index=False)
    z=pd.DataFrame(contrasts)
    main=z.method=='fresh_new'
    assert main.sum()==4
    z.loc[main,'holm']=holm(z.loc[main,'p_sign'])
    tab(588,'arms',summaries)
    tab(588,'differences',z)
    print(pd.DataFrame(summaries).round(6).to_string(index=False))
    print(z.loc[main].round(6).to_string(index=False))


if __name__=='__main__':
    jobs=list(sources())
    assert len(jobs)==126
    with ProcessPoolExecutor(3)as ex:
        replay=list(ex.map(batch,jobs))
    report(replay)
