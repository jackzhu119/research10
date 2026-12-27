"""S521. Separate priority shared across displays from depletion alone."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from priority_assignment import OUT as SIM,select,describe,NAMES,DRAWS
from fit_forecasts import load
from rotation_decomposition import save


OUT=BASE/'s521out'
TAGS=['observed','uniform','priority','renewed','permuted_slots','permuted_rows']


def fresh(n,m,k):
    if min(n,m)<2 or not 0<=k<=min(n,m):raise ValueError('invalid overlap')
    p=k/n*(k-1)/(m-1)+(n-k)/n*k/m
    a=.5-k*(m-k)/(2*n*(m-1)**2)
    np.testing.assert_allclose(a,.5+.5*(m*p-k)/(m-1),atol=2.e-15,rtol=0)
    return p,a


def feasible(groups,y,K,ignore_blank=False):
    """Observed order under an unknown one-pass priority permutation.

    For every path, prioritize the consumed identities in their consumption
    order and append the unused ones. At each step the chosen eligible
    symbol then precedes every other eligible one. Fallback can choose a
    displayed identity iff no eligible symbol remains. A hidden previous
    absent prompt can exclude one symbol outside its preceding display.
    """
    if len(groups)!=len(y):raise ValueError('length')
    alphabet=frozenset(range(K))
    states={alphabet}
    last=-1
    ex=[-1]
    for g,s in zip(groups,y):
        u=frozenset(g)
        if len(u)!=len(g)or not u<=alphabet or not u:raise ValueError('invalid panel')
        if s<0:
            if u==alphabet:return False
            ex=[-1] if ignore_blank else alphabet-u
            last=-1;continue
        if s not in u:return False
        keep=set()
        for r in states:
            on=r&u
            for prev in ([last]if last>=0 else ex):
                b=on-{prev}
                if s in b:keep.add(r-{s})
                elif not b:keep.add(r)
        if not keep:return False
        states=keep
        last=s
    return True


def renewed(g,flags,rng,K=28,draws=DRAWS):
    r,n,m=draws,*g.shape
    available=np.ones((r,K),bool)
    y=np.full((r,n),-1,int)
    index=np.arange(r);last=np.full(r,-1)
    for i,a in enumerate(g):
        if not flags[i]:
            last=rng.choice(np.setdiff1d(np.arange(K),a),size=r)
            continue
        allowed=available[:,a]&(last[:,None]!=a)
        # Use independent continuous ranks on every row. In a fallback
        # all symbols receive the same increment and the maximum is uniform.
        j=(allowed+rng.random((r,m))).argmax(1)
        take=allowed[index,j]
        last=a[j]
        y[:,i]=last
        available[index[take],last[take]]=False
    return y


def permuted(g,y,rng,draws=DRAWS):
    """Shuffle whole marked rows; keep all symbols, slots and target counts."""
    take=np.flatnonzero(y>=0)
    r=len(take)
    p=np.broadcast_to(np.arange(len(y)),(draws,len(y))).copy()
    p[:,take]=take[rng.random((draws,r)).argsort(1)]
    cur=p[:,take]
    prev=np.where(take>0,p[:,take-1],len(y))
    vectors=(1<<g.astype(np.int64)).sum(1)
    before=np.append(vectors,0)[prev]
    overlap=np.bitwise_count(before&vectors[cur]).astype(int)
    target=y[cur]
    h=(before&(1<<target.astype(np.int64)))!=0
    a=.5+.5*(g.shape[1]*h-overlap)/(g.shape[1]-1)
    return np.column_stack([a.mean(1),a[:,:28].mean(1),a[:,28:].mean(1),
             np.repeat(len(np.unique(y[take])),draws),h.mean(1),(target[:,1:]==target[:,:-1]).mean(1)])


def collect(f):
    g=load('display',f)['code'].reshape(55,14).astype(int)
    y=load('answers',f)['target'].reshape(55,14)
    h=y.any(1)
    selected=np.where(h,np.where(y,g,-1).max(1),-1)
    data={}
    data['observed']=np.tile(describe(g,selected),(DRAWS,1))
    with np.load(SIM/'sim'/f'{f:03d}.npz')as z:
        for s in ('priority','uniform'):data[s]=z[s]
    w=renewed(g,h,np.random.default_rng([521,1,f]))
    assert feasible(g,w[0],28)
    data['renewed']=describe(g,w)
    rng=np.random.default_rng([521,2,f])
    actual=y[h].argmax(1)
    slots=actual[rng.random((DRAWS,len(actual))).argsort(1)]
    shuffled=np.full((DRAWS,len(y)),-1,int)
    shuffled[:,h]=g[np.flatnonzero(h),slots]
    data['permuted_slots']=describe(g,shuffled)
    data['permuted_rows']=permuted(g,selected,np.random.default_rng([521,3,f]))
    report=dict(file=f,possible=int(feasible(g,selected,28)),
                sufficient=int(feasible(g,selected,28,True)))
    return report,np.stack([data[k]for k in TAGS])


def run():
    OUT.mkdir(exist_ok=True)
    v=select();allfiles=[];m=[]
    for f,row in v[v.default].iterrows():
        report,x=collect(f)
        allfiles.append(dict(**report,person=row.people,mode=row.task))
        m.append(x)
    d=pd.DataFrame(allfiles);m=np.stack(m)
    d.to_csv(OUT/'support.csv',index=False)
    save(OUT/'controls.npz',values=m,tags=np.array(TAGS),names=np.array(NAMES))
    q=pd.read_csv(SIM/'first_pair.csv')
    b=np.array([fresh(14,14,k)for k in q.k])
    tab(521,'first',[dict(files=len(q),observed=q.actual.mean(),priority=q.expected.mean(),
                         renewed=b[:,1].mean(),uniform=.5)])
    out=[];compatible=[]
    for task,cases in [('both',d),*d.groupby('mode')]:
        compatible.append(dict(mode=task,files=len(cases),people=cases.person.nunique(),
                           compatible=cases.possible.sum(),without_exclusion=cases.sufficient.sum()))
        people=np.stack([m[part.index].mean(0)for _,part in cases.groupby('person')])
        for name,a in zip(TAGS,people.mean(0)):
            for k,t in zip(NAMES,a.T):
                out.append(dict(mode=task,people=len(people),files=len(cases),assignment=name,metric=k,
                        mean=t.mean(),q025=np.quantile(t,.025),q975=np.quantile(t,.975)))
    tab(521,'compatibility',compatible);tab(521,'replay',out)
    z=pd.DataFrame(out)
    print(compatible)
    print(z[z['mode']=='both'].pivot(index='assignment',columns='metric',values='mean').round(6).to_string())


if __name__=='__main__':run()
