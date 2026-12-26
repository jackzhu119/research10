"""S350. Identifying a participant average is a separate constraint.

Given nuisance A and indicators T for each participant times the target,
common-theta unbiasedness requires w'A=0, sum(w'T)=1. Unbiasedness for
the participant-average under arbitrary slopes requires w'T=1'/P.
Solve both systems for a minimum norm vector. If inconsistent, residual
r=b-Fw is in ker(F') with r'b>0, supplying two indistinguishable mean
vectors differing in the estimand. This is model-specific identification,
not inference for a causal estimand or a test of constant slopes.
"""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.sparse import hstack,coo_matrix
from scipy.sparse.linalg import lsmr
from scipy.stats import rankdata
from transition_design import ROOT,BASE,reads,transitions,matrix,projection
from clean_support import clean,target
from transition_outcomes import estimate
def indicator(z,v=None):
    z=np.asarray(z)
    c=np.unique(z,axis=0,return_inverse=True)[1].ravel()
    if v is None:v=np.ones(len(c))
    return coo_matrix((v,(np.arange(len(c)),c)),shape=(len(c),max(c)+1)).tocsr()
def nuisance(x,p,block,method):
    common=matrix(x,3)
    if method=='offset':extra=[indicator(p)]
    elif method=='blocks':extra=[indicator(np.c_[p,block])]
    else:
        cols={'displays':[(0,1),(2,3)],'pairs':combinations(range(4),2),
              'triples':combinations(range(4),3)}[method]
        extra=[indicator(np.c_[p,x[:,s]])for s in cols]
        if method=='triples':return hstack(extra,format='csr')
    return hstack([common,*extra],format='csr')
def solve(A,T):
    F=hstack([A,T],format='csr').T.tocsr()
    b=np.r_[np.zeros(A.shape[1]),np.ones(T.shape[1])/T.shape[1]]
    r=lsmr(F,b,atol=2.e-14,btol=2.e-14,maxiter=10*min(F.shape))
    if r[1]not in [1,2,4,5]:raise ArithmeticError(r[1])
    w=r[0];res=b-F@w;d=np.linalg.norm(res)
    err=np.max(abs(F.T@res))
    if d>1.e-8:
        assert d>1.e-6 and err<1.e-8 and res@b>0
        assert abs(res@b-d*d)<1.e-7
        return None,d,err
    return w,d,err
def outcomes(t):
    y=t.ReactionTime.to_numpy(float);ok=t.Correctness.eq(1).to_numpy()
    pos=ok&(y>0)
    score=np.ones(len(t));time=y.copy()
    for _,g in t.groupby('id'):
        a=g.index.to_numpy();good=a[pos[a]]
        score[good]=rankdata(y[good],method='average')/len(good)
        time[a[~pos[a]]]=y[good].max()
    return dict(recorded=ok.astype(float),rt=y,rt_current=y,rank=score,penalty=time),pos
def make(t):
    x,p,j=transitions(t,1);assert np.all(clean(x))
    y,ok=outcomes(t)
    return x,p,j,{k:q[j]for k,q in y.items()},dict(all=np.ones(len(j),bool),
            both=ok[j]&ok[j-1],current=ok[j])
def heterogeneity(name,t):
    x,p,j,y,sel=make(t)
    b=t.block.to_numpy()[j]
    for mask,v in sel.items():
        z=x[v];u=p[v]
        assert len(np.unique(u))==24
        tasks={'all':['recorded']+(['rank','penalty']if name.startswith('letter')else []),
               'both':['rt'],'current':['rt_current']}[mask]
        for m in ['offset','blocks','displays','pairs','triples']:
            A=nuisance(z,u,b[v],m)
            for mode in ['common','average']:
                T=indicator(u,target(z))if mode=='average'else target(z)[:,None]
                w,d,e=solve(A,T)
                if w is not None and mode=='average':
                    np.testing.assert_allclose(np.bincount(u,weights=w*target(z)),1/24,atol=1.e-8)
                if mode=='common'and m=='offset':
                    np.testing.assert_allclose(w,projection(z,3,u)[0],atol=1.e-8)
                for key in tasks:
                    yield dict(study=name,metric=key,method=m,mode=mode,usable=v.sum(),
                            residual=d,certificate=e,**estimate(z,u,y[key][v],w))
def menus(name,t):
    x,p,j,y,sel=make(t);a=t.Condition.to_numpy()[j]
    for h in sorted(np.unique(a)):
        for tag,member in [('only',a==h),('drop',a!=h)]:
            for key,v in [('rt',sel['both']),('recorded',sel['all'])]:
                idx=v&member;z=x[idx];u=np.unique(p[idx],return_inverse=True)[1]
                w=projection(z,3,u)[0]
                yield dict(study=name,menu=h,mode=tag,metric=key,people=len(np.unique(u)),usable=idx.sum(),
                    **estimate(z,u,y[key][idx],w))
def scripts(t):
    out={}
    for _,g in t.groupby('id'):
        k=tuple(zip(g.rel,g.irr))
        assert k not in out
        out[k]=g
    return out
def paired(l,r,a,b):
    first=scripts(a);second=scripts(b);k=sorted(first.keys()&second.keys())
    def prepare(z):
        t=pd.concat([z[q].assign(id=i)for i,q in enumerate(k)],ignore_index=True)
        return make(t)
    x,p,j,y,sel=prepare(first);xx,pp,jj,yy,ss=prepare(second)
    assert np.array_equal(x,xx)and np.array_equal(p,pp) and np.array_equal(j,jj)
    for metric,q in [('rt','both'),('rt_current','current'),('recorded','all'),('rank','all'),('penalty','all')]:
        v=sel[q]&ss[q];u=p[v];z=x[v]
        w=projection(z,3,u)[0]
        d=(y[metric]-yy[metric])[v]
        yield dict(left=l,right=r,metric=metric,shared=len(k),available=len(x),usable=v.sum(),
               left_est=w@y[metric][v]if w is not None else np.nan,
               right_est=w@yy[metric][v]if w is not None else np.nan,**estimate(z,u,d,w))
def run():
    out=ROOT/'results/S350';out.mkdir(exist_ok=True)
    tasks={name:t for name,t in reads()if name=='colour'or name.startswith('letter')}
    a=pd.DataFrame(u for name,t in tasks.items()for u in heterogeneity(name,t))
    a.to_csv(out/'sensitivity.csv',index=False)
    b=pd.DataFrame(u for name,t in tasks.items()for u in menus(name,t))
    b.to_csv(out/'menus.csv',index=False)
    c=pd.DataFrame(u for l,r in combinations([v for v in tasks if v.startswith('letter')],2)
                for u in paired(l,r,tasks[l],tasks[r]))
    c.to_csv(out/'schedules.csv',index=False)
    print(a[a.metric=='rt'].pivot(index=['study','mode'],columns='method',values='estimate').round(4))
    print(a[(a.study=='letter2B')&(a['mode']=='common')].pivot(index='metric',columns='method',values='estimate').round(5))
    print(b[(b.study=='letter2B')&(b.metric=='rt')][['menu','mode','supported','estimate','cost']].round(4).to_string(index=False))
    print(c[c.metric=='rt'][['left','right','metric','shared','usable','left_est','right_est','estimate']].round(4).to_string(index=False))
if __name__=='__main__':run()
