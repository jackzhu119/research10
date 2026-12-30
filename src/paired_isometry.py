"""S424. An anchored compression with two Gaussian reference laws.

The rows of A are orthonormal and span a totally isotropic subspace of C-I.
Hence (A tensor I) applied to a zero-mean Gaussian with covariance
I tensor S1 + C tensor S2 has covariance I tensor (S1+S2). The two common
spatial factors may differ. The claim concerns the projected data, not any
released timing metadata, individual channels after a nonlinear pre-filter,
arbitrary colored noise, or error rates on physical counterfactuals.

For inertia (p,q,z), projection of a neutral subspace onto the positive and
null coordinates has no kernel, and similarly for the negative and null ones.
Thus its dimension is at most z+min(p,q). Pairing opposite signs attains the
bound. The *anchored* construction has an additional sufficient condition:
it reserves compensating modes orthogonal to both T and T(C-I). Its failure
does not rule out every solution. For square nonsingular maps that transport
I to a fixed covariance, a common postwhitening makes each map orthogonal.
Thus the second covariances must be isospectral by orthogonal similarity.
"""
from functools import lru_cache
import sys,time
import numpy as np
import pandas as pd
from scipy.linalg import eigh,svd
from first_order import BASE,LCD,tab
from held_appliance import pool
from schedule_transport import inputs,zero_mean,inverse,responses
from erp_compact_transport import ANISO,time_basis,quadratic,compressed
from appliance_eeg import center,regularized_direction,idx,interval,hit
from noise_pretraining import newton
from rotation_decomposition import save

HOME=BASE/'s424features'
OUT=BASE/'s424out'
MODES=('real','clock','disjoint','mixed','colored','anisotropic')
METHODS=('anchor','single','paired','sign')


def orient(B):
    """Canonicalize each row. Repeated axes use the same canonical input order."""
    k=np.argmax(abs(B),axis=1)
    return np.where((B[np.arange(len(B)),k]<0)[:,None],-B,B)


def inertia(e,tol):
    p=int(np.sum(e>tol));q=int(np.sum(e < -tol));z=len(e)-p-q
    return p,q,z,z+min(p,q)


def pair_map(C,T):
    """Map returning positive/negative companion choices and diagnostics."""
    d,n=T.shape
    I=np.eye(d)
    np.testing.assert_allclose(T@T.T,I,atol=1e-10)
    np.testing.assert_allclose(C,C.T,atol=1e-10)
    D=C-np.eye(n)
    e=eigh(D,driver='evd',eigvals_only=True,check_finite=False)
    tol=n*np.finfo(float).eps*max(1.,np.max(abs(e)))
    assert e[0]>=-1-tol
    p,q,z,bound=inertia(e,tol)
    TD=T@D
    v,V=eigh(TD@T.T,driver='evd',check_finite=False)
    W=orient(V.T)
    constraints=np.vstack([T,TD])
    _,r,vt=svd(constraints,full_matrices=True,check_finite=False)
    rank=int(np.sum(r>max(constraints.shape)*np.finfo(float).eps*r[0]))
    N=vt[rank:]
    u,U=eigh(N@D@N.T,driver='evd',check_finite=False)
    a,b,c,_=inertia(v,tol);aa,bb,cc,_=inertia(u,tol)
    stat=dict(width=n,target=d,positive=p,negative=q,zero=z,capacity=bound,
              pos_anchor=a,neg_anchor=b,rank=rank,pos_extra=aa,neg_extra=bb,
              trace=float(np.sum(e)+n),energy=float(np.sum((1+e)**2)),
              min_e=e[0]+1,max_e=e[-1]+1,
              feasible=int(a<=bb and b<=aa))
    if not stat['feasible']:return None,stat
    g=np.ones(d);h=np.zeros(d)
    extra=np.zeros_like(T)
    for sign in (1,-1):
        i=np.where(v*sign>tol)[0]
        j=np.where(-u*sign>tol)[0]
        i=i[np.argsort(-abs(v[i]),kind='stable')]
        j=j[np.argsort(-abs(u[j]),kind='stable')[:len(i)]]
        if not len(i):continue
        den=abs(v[i])+abs(u[j])
        g[i]=np.sqrt(abs(u[j])/den)
        h[i]=np.sqrt(abs(v[i])/den)
        extra[i]=orient(U[:,j].T@N)
    base=W.T@(g[:,None]*(W@T))
    aux=W.T@(h[:,None]*extra)
    pair=(base+aux,base-aux)
    stat.update(min_cosine=g.min(),mean_cosine=g.mean(),energy_kept=np.mean(g*g),
                movement=np.linalg.norm(pair[0]-T)/np.sqrt(d))
    for label,B in [('orth',np.eye(n)),('clock',C)]:
        err=max(np.max(abs(A@B@A.T-I))for A in pair)
        stat[label+'_error']=err
        assert err<1e-8,(label,err)
    return pair,stat


@lru_cache(None)
def fine():
    U=np.repeat(zero_mean(80),5,axis=1)/np.sqrt(5)
    L=time_basis()[1]
    A=L@U.T
    np.testing.assert_allclose(A@U,L,atol=1e-12)
    return U,A


def design(t,u,k):
    U,A=fine()
    r=len(t)//k
    assert np.all(np.bincount(u,minlength=k)==r)
    n=int(t[-1])+400
    Z=np.zeros((k,len(U),n))
    for tick,c in zip(t,u):Z[c,:,tick:tick+400]+=U
    z=Z.reshape(k*len(U),n)/np.sqrt(r)
    return z@z.T,np.kron(np.eye(k),A)


def canonical(ids):
    p=np.argsort(np.unique(ids,return_index=True)[1])
    inv=np.argsort(p)
    return inv[ids],p,inv


def prepare(ids,t,data):
    k=int(max(ids))+1
    u,p,inv=canonical(ids)
    C,T=design(t,u,k)
    G=T@C@T.T
    e=np.max(abs(G-compressed(t,u,k)))
    assert e<1e-10
    pair,s=pair_map(C,T)
    s['anchor_gram_error']=e
    V,d=inverse(G)
    s['single_rank']=d['rank']
    if pair is None:return None,s
    A=V(T)if V else np.full_like(T,np.nan)
    mats=np.stack([T,A,*pair])
    U=fine()[0]
    values=[]
    for x in data:
        z=(U@x[p]).reshape(len(C),-1)
        values.append((mats@z).reshape(len(mats),k,12,-1)[:,inv])
    return np.stack(values),s


def checks():
    rng=np.random.default_rng(424)
    a=[]
    for name,C in [('definite',2*np.eye(6)),('identical',np.eye(6)),
                   ('mixed',np.diag([1.2,.8,.5,1.5,.3,1.7])),
                   ('one_side',np.diag([1.,1.,1.,.5,.3,.1])),
                   ('short',np.diag([.5,.5,1.5,1.5]))]:
        T=np.eye(len(C))[:2]
        pair,stat=pair_map(C,T)
        assert stat['feasible']==int(name!='definite')
        if pair is not None:
            A=pair[0]
            S=rng.normal(size=(2,4,4));S=S@S.transpose(0,2,1)
            M=np.kron(A,np.eye(4))
            K=np.kron(C,S[0])+np.kron(np.eye(len(C)),S[1])
            stat['mixture_error']=np.max(abs(M@K@M.T-np.kron(np.eye(2),S.sum(0))))
            assert stat['mixture_error']<1e-9
        a.append(dict(case=name,**stat))
    for k in (4,6):
        ids=np.concatenate([rng.permutation(k)for _ in range(10)])
        t=np.r_[0,rng.integers(48,90,len(ids)-1).cumsum()]
        p=rng.permutation(k)
        x=rng.normal(size=(k,400,3))
        q,s=prepare(ids,t,[x])
        z,_=prepare(p[ids],t,[x[np.argsort(p)]])
        s['relabel_error']=np.max(abs(q-z[:,:,p]))
        assert s['relabel_error']<1e-10
        a.append(dict(case='simulated_%s'%k,**s))
    tab(424,'checks',a)
    print(pd.DataFrame(a)[['case','capacity','target','feasible','clock_error','relabel_error']])


def make(name,j,f):
    path=HOME/name/('%04d.npz'%j)
    if path.exists():return
    ids,t,data=inputs(f,j)
    data['anisotropic']=data['clock']*ANISO
    data['mixed']=(data['clock']+data['disjoint']*(ANISO/np.sqrt(np.mean(ANISO**2))))/np.sqrt(2)
    tic=time.perf_counter()
    Y,s=prepare(ids,t,[data[key]for key in MODES])
    s.update(elapsed=time.perf_counter()-tic,first=ids[0],last=ids[-1],cue=f.cue-1,index=j)
    if Y is not None:
        # Fixed quadratic features plus real ERP coordinates for an independent
        # common held-person linear readout. All scoring uses unseen subjects.
        X=np.stack([np.stack([quadratic(q)for q in m])for m in Y])
        s['X']=X.astype(np.float32)
        s['real']=Y[0].astype(np.float32)
        if name=='LCD':
            with np.load(BASE/'s387out'/f.g/'weights.npz')as a:w0=a[str(f.person)]
            w=time_basis()[2].T@center(w0.reshape(12,31))
            s['scores']=(Y*w).sum((-1,-2))
            r=responses(data['real'],w0)
            np.testing.assert_allclose(s['scores'][0,0],r,rtol=1e-9,atol=1e-8)
    save(path,**s)
    return s['feasible']


def run(name):
    fr=pool(name)[0];tic=time.monotonic()
    (HOME/name).mkdir(exist_ok=True,parents=True)
    for j,f in enumerate(fr):
        feasible=make(name,j,f)
        if feasible is not None and (j%200==0 or j==len(fr)-1):
            print(name,j,feasible,round(time.monotonic()-tic,2),flush=True)


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='checks':checks()
        else:run(cmd)
