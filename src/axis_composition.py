"""S431. Within-command physical axis decomposition and finite common support."""
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from first_order import BASE,tab
from physical_commands import replay,OUT as PRIOR,NAMES
from appliance_eeg import idx,interval

OUT=BASE/'s431out'


@lru_cache(None)
def support(points):
    """Union of positive supports of all feasible bases (at most 3 points)."""
    V=np.array(points,dtype=int)
    use=(V==0).all(axis=1)
    def det(a,b):
        return int(a[0]*b[1]-a[1]*b[0])
    for i,j in combinations(range(len(V)),2):
        if det(V[i],V[j])==0 and V[i]@V[j]<0:use[[i,j]]=True
    for i,j,k in combinations(range(len(V)),3):
        x,y,z=V[i],V[j],V[k]
        v=np.array([det(y,z),det(z,x),det(x,y)])
        if v.min()>0 or v.max()<0:use[[i,j,k]]=True
    return use


def joint_weights(counts,numer):
    """Max entropy on the minimal face of the finite moment hull.
    Integer tests treat the boundary as a separate, estimable case.
    """
    u,r,n=np.unique(2*counts-numer,axis=0,return_inverse=True,return_counts=True)
    active=support(tuple(map(tuple,u.tolist())))
    if not active.any():return None
    x=u[active]
    q=np.log(n[active])
    _,s,V=np.linalg.svd(x,full_matrices=False)
    D=x@V[s>max(x.shape)*np.finfo(float).eps*max(s,default=0)].T
    w=np.zeros(D.shape[1])
    for step in range(100):
        z=D@w+q
        p=softmax(z)
        g=p@D
        if np.linalg.norm(g)<1.e-11:break
        H=(D.T*p)@D-np.outer(g,g)
        v=np.linalg.solve(H,g)
        a=1.
        while logsumexp(D@(w-a*v)+q)>logsumexp(z)-.01*a*(g@v)+1e-13:
            a*=.5
            if a<1.e-12:raise ValueError('descent')
        w-=a*v
    else:raise ValueError('convergence')
    P=np.zeros(len(u))
    P[active]=p/n[active]
    weights=P[r]
    np.testing.assert_allclose(weights@counts,numer/2,atol=1.e-9,rtol=0)
    assert abs(weights.sum()-1)<1e-9
    return weights


def one_axis(counts,numer):
    m=numer/2
    a,b=int(np.floor(m)),int(np.ceil(m))
    low,high=counts==a,counts==b
    if not low.any()or not high.any():return None
    z=low*(1-m+a)/low.sum()+high*(m-a)/high.sum()
    assert np.isclose(z.sum(),1) and abs(z@counts-m)<1e-12
    return z


def hit_axis(A,y):
    q=A.max(-1,keepdims=True)-A<1e-10
    return np.take_along_axis(q,y[None,:,None,None],axis=3)[...,0]/q.sum(-1)


def extra(meta,A,F,y):
    if len(F)<3:return [],[]
    ix=np.array(list(combinations(range(len(F)),3)))
    c=F[ix].sum(1)
    q=hit_axis(A[ix].sum(1),y)
    coverage=[]
    results=[]
    for kind in ['one','both']:
        for axis in ([0,1]if kind=='one'else [0]):
            W=[(one_axis(c[:,axis],a)if kind=='one'else joint_weights(c,a))for a in (1,3)]
            coverage.append(dict(**meta,kind=kind,axis=axis,uniform=W[0]is not None,half=W[1]is not None,
                     supported=all(p is not None for p in W)))
            if W[0]is None or W[1]is None:continue
            for policy,w in zip(['uniform','half'],W):
                for train in ['uniform','half']:
                    i=NAMES.index(('local',train,'erp'));j=NAMES.index(('local',train,'joint'))
                    e=q[:,:,i];r=q[:,:,j]
                    a,b=axis,1-axis
                    U=e[:,a]*e[:,b]
                    V=r[:,a]*r[:,b]
                    G=(r[:,a]-e[:,a])*(r[:,b]+e[:,b])*.5
                    H=(r[:,b]-e[:,b])*(r[:,a]+e[:,a])*.5
                    assert np.max(abs(V-U-G-H))<1e-12
                    out=dict(erp=U,joint=V,gain=V-U,via_chosen=G,via_other=H,
                        chosen_gain=r[:,a]-e[:,a],other_gain=r[:,b]-e[:,b],
                        chosen_rate=c[:,a]/3,other_rate=c[:,b]/3,
                        mixed=r[:,a]*e[:,b],mixed_gain=r[:,a]*e[:,b]-U)
                    results.append(dict(**meta,kind=kind,axis=axis,train=train,policy=policy,
                           effective=1/(w@w),positive=int((w>0).sum()),**{key:w@v for key,v in out.items()}))
    return results,coverage


def solve():
    OUT.mkdir(exist_ok=True)
    a=[];b=[];start=0
    for g in ('EP','SP','L'):
        if g!='EP':
            for meta,A,F,y in replay(g,start):
                assert meta['axes']==2
                r,z=extra(meta,A,F,y)
                a.extend(r);b.extend(z)
        start+=len(pd.read_csv(BASE/'s428features'/(g+'-records.csv')))
    d=pd.DataFrame(a);c=pd.DataFrame(b)
    d.to_csv(OUT/'outcomes.csv',index=False);c.to_csv(OUT/'support.csv',index=False)
    checks=[];coverage=[];result=[]
    old=pd.read_csv(PRIOR/'scores.csv',dtype={'person':str})
    for (tag,kind),h in c.groupby(['tag','kind']):
        e=h[h.supported]
        coverage.append(dict(group=tag,kind=kind,commands=h.command.nunique(),choices=len(h),
               uniform_only=int((h.uniform&~h.half).sum()),half_only=int((~h.uniform&h.half).sum()),
               both=h.supported.sum(),matched_commands=e.command.nunique(),matched_people=e.person.nunique()))
    for (tag,kind,train),q in d.groupby(['tag','kind','train']):
        keys=['person','command']
        fields=list(q.columns[q.columns.get_loc('effective'):])
        h=q.groupby(keys+['policy'])[fields].mean()
        a=h.xs('half',level='policy');b=h.xs('uniform',level='policy')
        for test,u in [('half',a),('uniform',b),('shift',a-b)]:
            if kind=='one':
                v=old[(old.tag==tag)&(old.m==3)&(old.subset=='matched')&(old.test==test)].set_index('command')
                assert len(v)==len(u)
                for name in ('erp','joint'):
                    i=NAMES.index(('local',train,name))
                    err=abs(u[name].to_numpy()-v.loc[u.index.get_level_values('command'),'m%d'%i].to_numpy()).max()
                    assert err<1.e-10
                    checks.append(dict(group=tag,train=train,test=test,model=name,commands=len(u),error=err))
            p=u.groupby(level='person').mean()
            ii=idx(tag,[tag]*len(p),seed=431)
            for key in p:
                result.append(dict(group=tag,kind=kind,train=train,test=test,metric=key,commands=len(u),
                        people=len(p),**interval(p[key].to_numpy(),ii)))
    tab(431,'coverage',coverage);tab(431,'parity',checks);tab(431,'changes',result)
    print(pd.DataFrame(coverage).to_string(index=False))
    print(pd.DataFrame(result).query("train=='half' and metric in ['gain','via_chosen','via_other','mixed_gain','chosen_rate','other_rate']").pivot(
                   index=['group','kind','test'],columns='metric',values='estimate').round(4).to_string())


if __name__=='__main__':solve()
