"""S386. Split ordered identifiers, EEG evidence and repeated script/ordinal priors.
Only physical masks are allowed into the schedule view. Past recordings are
distinguished from other-participant test transcripts, which form a stress test.
"""
import sys
from functools import cached_property
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
import hashlib
import numpy as np
import pandas as pd

from first_order import BASE,tab
from appliance_eeg import regularized_direction,fit_logit,hit,idx,interval
from panel_native import masks
from tu_panels import folders,ITEMS
from marker_masks import pmf

BNCI=('als','matrix','geo','guger','char')
TU=('Center','AMUSE','PASS','RSVP')
OUT=BASE/'s386out'


@dataclass
class Choice:
    person:int
    stage:int
    number:int
    X:np.ndarray
    P:np.ndarray
    A:np.ndarray
    y:int
    def __post_init__(self):
        assert 0<=self.y<self.A.shape[1] and len(self.X)==len(self.P)==len(self.A)
        assert self.A.sum(0).min()>0 and np.isfinite(self.X).all()and np.isfinite(self.P).all()
    @property
    def truth(self):return self.A[:,self.y].astype(bool)
    @cached_property
    def schedule(self):return hashlib.sha256(np.ascontiguousarray(self.A,dtype='u1').tobytes()).hexdigest()


def space(z):
    a=z[...,:8].astype(float)
    return (a-a.mean(axis=-1,keepdims=True)).reshape(len(a),-1)


def old_bnci(tag):
    truth=pd.read_csv(BASE/'s293a/trials.csv.gz').set_index(['tag','person','run','trial']).target
    parts=defaultdict(list)
    for fn in sorted((BASE/'s293features').glob(tag+'-*.npz')):
        _,person,run=fn.stem.split('-')
        i,j=int(person),int(run)
        with np.load(fn,allow_pickle=False)as z:
            for m,phi in enumerate(z['physical']):
                A=masks(phi,int(phi.max()+1))
                parts[i].append((j,space(z['post'][m]),space(z['pre'][m]),A,int(truth.loc[(tag,i,j,m)])))
    for i,part in parts.items():
        runs={a[0]for a in part}
        cut=sum(v[0]<max(runs) for v in part) if len(runs)>1 else len(part)//2
        for l,(_,x,p,a,y) in enumerate(part):
            yield Choice(i,int(l>=cut),l-cut if l>=cut else l,x,p,a,y)


def old_tu(tag):
    f=BASE/('s295checks-'+tag)/'episodes.csv.gz'
    q=pd.read_csv(f).set_index(['person','stage','trial'])
    # S295 uses the ordinal over eligible folders; PASS source suffixes have intentional holes.
    for i,path in enumerate(folders(BASE,tag)):
        native=pd.read_csv(path/'trials.csv').set_index(['stage','trial'])
        assert set(native.index)==set(q.xs(i,level='person').index)
        for stage in [0,1]:
            with np.load(path/('view%d.npz'%stage)) as z:
                t=z['ticks']
                ids=z['physical'].astype(int)
                target=z['trial']
                supported=z['complete_pre']&z['complete_post']
                a=space(z['post']);b=space(z['pre'])
                for j in np.unique(target):
                    row=q.loc[(i,stage,int(j))]
                    assert row.script==native.loc[(stage,int(j)),'script']
                    at=np.flatnonzero(target==j)
                    at=at[np.argsort(t[at])]
                    if not row.score or not np.all(supported[at]):continue
                    if len(np.unique(t[at]))<len(at):continue
                    A=np.eye(ITEMS[tag],dtype=bool)[ids[at]]
                    if not np.all(A.sum(0)):continue
                    yield Choice(i,stage,int(row.order),a[at],b[at],A,int(row.choice))


def eeg(ref,other,attr):
    x=np.vstack([getattr(v,attr)for v in ref])
    y=np.concatenate([v.truth for v in ref])
    w=regularized_direction(x,y)
    return np.stack([v.A.T@(getattr(v,attr)@w)/v.A.sum(0) for v in other])


def center(a):return a-a.mean(axis=1,keepdims=True)


def fit(train,test):
    if len(train)<2:raise ValueError('no calibration')
    k=train[0].A.shape[1]
    width=min(len(v.A)for v in train)
    n=len(train)
    # OOF by entire calibration commands. No feature scaling from the test set.
    fold=np.arange(n)%min(5,n)
    a=np.empty((n,k))
    for f in np.unique(fold):
        a[fold==f]=eeg([r for i,r in enumerate(train) if fold[i]!=f],
                       [r for i,r in enumerate(train) if fold[i]==f],'X')
    b=eeg(train,test,'X')
    pre=eeg(train,test,'P')
    a=center(a)
    unit=np.sqrt(np.mean(a*a))
    if unit<=0:raise ValueError('constant evidence')
    a=a[...,None]/unit;b=center(b)[...,None]/unit
    def design(sets):
        X=np.zeros((len(sets),k,width))
        for j,u in enumerate(sets):
            t=min(len(u.A),width)
            X[j,:,:t]=u.A[:t].T
        return X-X.mean(axis=1,keepdims=True)
    x=design(train);z=design(test)
    y=np.array([u.y for u in train])
    s=fit_logit(x,y)
    w=fit_logit(np.concatenate([x,a],axis=2),y)
    v=fit_logit(a,y)
    q=b[...,0]*w[-1]
    observed=z@w[:-1]
    # Permuting the position coordinates within each observed prefix, which
    # preserves unequal candidate counts, need not erase frequency information.
    integrated=np.empty_like(q)
    for j,u in enumerate(test):
        l=min(width,len(u.A))
        integrated[j]=z[j,:,:l].sum(1)*w[:l].mean()
    prior=np.bincount(y,minlength=k)
    return dict(eeg=b[...,0],eeg_signed=b[...,0]*v[0],pre=pre,order=z@s,joint=observed+q,
                sym_joint=integrated+q,zero_eeg=observed,mean_evidence=q,prior=np.broadcast_to(prior,q.shape)),width


def scores(tag,items):
    p=sorted(set(v.person for v in items))
    d=[r for r in items if r.stage==1]
    rows=[]
    for i in p:
        train=[v for v in items if v.person==i and v.stage==0]
        test=[v for v in d if v.person==i]
        other=[v for v in d if v.person!=i]
        if not train or not test:raise ValueError((tag,i,len(train),len(test)))
        forecast,w=fit(train,test)
        for j,u in enumerate(test):
            k=u.A.shape[1]
            support=u.A.sum(0)
            res={a:x[j]for a,x in forecast.items()}
            res.update(first=u.A[0].astype(float),frequency=support,first_axis=u.A[0].astype(float))
            if u.A[0].sum()>1:
                # First row and first column, without taking any target input.
                mask=u.A[0].copy()
                for r in u.A[1:]:
                    if (mask&r).sum()==1:
                        res['first_axis']=(mask&r).astype(float)
                        break
            for name,pool in [('ordinal',[v.y for v in other if v.number==u.number]),
                              ('same_script',[v.y for v in other if v.schedule==u.schedule])]:
                res[name]=np.bincount(pool,minlength=k)
            meta=dict(tag=tag,person=i,number=u.number,train=len(train),test=len(test),k=k,
                n=len(u.A),prefix=w,short=len(u.A)<w,sequence=u.schedule,y=u.y,
                first_contains=int(u.A[0,u.y]),first_fraction=u.A[0].mean(),
                same_script_support=res['same_script'].sum(),ordinal_support=res['ordinal'].sum())
            for name,v in res.items():
                pr=pmf(v)
                rows.append(dict(**meta,model=name,hit=pr[u.y],ties=(pr>0).sum(),
                                 **{'p'+str(c):x for c,x in enumerate(pr)}))
    r=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    r.to_csv(OUT/(tag+'.csv'),index=False)
    print(tag,len(d),len(p),r[r.model.isin(['eeg','prior','first','order','joint','ordinal','same_script'])].groupby(
        ['model','person']).hit.mean().groupby('model').mean().round(4).to_dict(),flush=True)
    return r

def summarize(tags):
    agg=[];contrast=[];coverage=[]
    for tag in tags:
        z=pd.read_csv(OUT/(tag+'.csv'))
        q=z[z.model=='first']
        meta=dict(tag=tag,people=q.person.nunique(),blocks=len(q),commands=q.k.iloc[0])
        coverage.append(dict(**meta,train_min=q.train.min(),train_max=q.train.max(),
               unique_orders=q.sequence.nunique(),ordinal_supported=(q.ordinal_support>0).sum(),
               order_supported=(q.same_script_support>0).sum(),prefix_min=q.prefix.min(),prefix_max=q.prefix.max(),
               shorter=q.short.sum(),first_contains=q.first_contains.mean(),set_chance=q.first_fraction.mean()))
        h=z.pivot_table(index='person',columns='model',values='hit')
        draws=idx(tag,[tag]*len(h),seed=386)
        for model,a in z.groupby('model'):
            baseline=[];delta=[]
            rng=np.random.default_rng(386)
            pcols=['p%d'%i for i in range(meta['commands'])]
            for person,d in a.groupby('person'):
                N=len(d);y=d.y.astype(int).to_numpy()
                pr=d[pcols].to_numpy()
                j=np.arange(N)
                assert np.allclose(pr.sum(axis=1),1)
                null=pr[j,y[(j[None,:]+j[:,None])%N]].mean(1)
                assert np.isclose(null[0],d.hit.mean())
                delta.append(null[rng.integers(N,size=10000)])
                baseline.append(null.mean())
            observed=h[model].mean()
            null=np.stack(delta).mean(0)
            agg.append(dict(**meta,model=model,mean_ties=a.ties.mean(),
                      shifted=np.mean(baseline),lift=observed-np.mean(baseline),
                      shift_p=(1+int(np.sum(null>=observed-1e-11)))/10001,**interval(h[model].to_numpy(),draws)))
        for a,b in [('joint','eeg'),('joint','sym_joint'),('joint','mean_evidence'),
                    ('order','prior'),('eeg','pre'),('ordinal','prior'),('same_script','prior')]:
            contrast.append(dict(**meta,contrast=a+'_minus_'+b,**interval((h[a]-h[b]).to_numpy(),draws)))
    for key,a in [('accuracy',agg),('contrasts',contrast),('coverage',coverage)]:tab(386,key,a)


if __name__=='__main__':
    if sys.argv[1]=='summary':
        summarize(sys.argv[2:] or BNCI+TU)
    else:
        for tag in sys.argv[1:]:
            scores(tag,list(old_bnci(tag) if tag in BNCI else old_tu(tag)))

