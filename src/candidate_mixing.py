"""S402. Change only which entire nontarget bundle is paired with the target.
This is a diagnostic using labels held by an evaluator, not a prediction procedure.
"""
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from first_order import BASE,LCD,tab,load_records,blocks
from lag_remainder import smooth,filter_mean
from bag_boundary import LAG,preprocess,aggregate
from donor_boundary import whiten
from appliance_eeg import idx,interval,hit,center,route
from noise_pretraining import D,weights,directed
from antisymmetric_lag import split

OUT=BASE/'s402out'


def transform(Z,w):
    """Map Y onto sum_l w_l Y(t+l) / [(T-|l|) C], with zero extension."""
    m=len(w)//2
    n,t,c=Z.shape
    assert len(w)==2*m+1 and t>m
    coef=w/(t-np.abs(np.arange(-m,m+1)))/c
    return fftconvolve(Z,coef[None,::-1,None],axes=1,mode='same')


def forms(z,d,which):
    n,k,t,c=z.shape
    if which=='odd':
        d=D[k]
        w=split(weights(k)[0])[0]
    elif which=='signed':
        w=np.zeros(2*d+1);w[0]=1.;w[-1]=-1.
    else:raise ValueError(which)
    f=filter_mean(z.reshape(n*k,t,c),smooth(d))
    X=f.reshape(n,k,-1)
    Y=transform(f,w).reshape(n,k,-1)
    assert np.allclose(X[0]@Y[0].sum(0),directed(f[:k],len(w)//2)@w,atol=1e-8)
    return X,Y


def pairs(n):
    i,j=np.indices((n,n))
    off=i!=j
    a=np.arange(n//2*2)
    return [('all_different',i[off],j[off]),('adjacent',a,a^1)]


def key_matrix(a,b,y,k):
    return np.where(np.arange(k)[None,:]==y,a[:,None],b[:,None])*k+np.arange(k)[None,:]


def margins(Q,y):
    return (Q[:,y]-Q.mean(1))*Q.shape[1]/(Q.shape[1]-1)


def evaluate(M,y):
    a=hit(M,np.full(len(M),y))
    return a.mean(),margins(M,y).mean()


def matrix(X,Y):
    k=X.shape[1]
    A=X.reshape(len(X)*k,-1);B=Y.reshape(len(X)*k,-1)
    R=A@B.T
    if not np.allclose(R+R.T,0,atol=1e-8):raise ArithmeticError('not antisymmetric')
    return (R-R.T)*.5


def covariance(X,Y,y):
    """Sample covariance in two vector spaces mapped by the fixed lag filter."""
    b=Y.sum(axis=1)-Y[:,y]
    a=X[:,y]
    n,k=len(a),X.shape[1]
    return k/(k-1)*np.sum((a-a.mean(0))*(b-b.mean(0)))/(n-1)


def cross(X,Y,y,linear=False):
    n,k=X.shape[:2]
    assert n>=2
    if not linear:M=matrix(X,Y)
    def select(i,j):
        ix=key_matrix(i,j,y,k)
        if linear:return X.reshape(-1)[ix]
        return M[ix[:,:,None],ix[:,None,:]].sum(2)
    rows=[]
    for method,i,j in pairs(n):
        before=select(i,i)
        after=select(i,j)
        a,b=evaluate(before,y);c,d=evaluate(after,y)
        nobs=len(set(i))
        if linear:cov=0.
        elif method=='all_different':cov=covariance(X,Y,y)
        else:
            # Pair-specific sample covariance then average over disjoint pairs.
            f=X[:nobs,y];g=Y[:nobs].sum(1)-Y[:nobs,y]
            cov=np.mean(np.sum((f[::2]-f[1::2])*(g[::2]-g[1::2]),1))*.5*k/(k-1)
        err=abs(b-d-cov)
        assert np.isclose(b-d,cov,rtol=1.e-8,atol=1.e-8),(err,b-d,cov)
        rows.append(dict(mixing=method,n=nobs,combinations=len(i),
                       diagonal=a,mixed=c,difference=a-c,
                       margin_diagonal=b,margin_mixed=d,margin_change=b-d,identity_error=err))
    return rows


def load(frames,view,seed):
    rng=np.random.default_rng(seed)
    raw=[]
    for f in frames:
        if view=='real':
            with np.load(BASE/'s383features'/f.g/(f.stream+'.npz'))as a:Z=a['sums']
        elif view=='clock':
            t=np.array(f.ticks)-f.ticks[0]
            Z=aggregate(rng.standard_normal((t[-1]+400,31)),t,np.array(f.digits)-1)
        elif view=='disjoint':
            Z=rng.standard_normal((f.k,400,31))*np.sqrt(10)
        else:raise ValueError(view)
        raw.append(preprocess(Z))
    # Label-free transductive sensor metric, identical for every permutation.
    return whiten(np.stack(raw))


def people(g):
    f=blocks(load_records(BASE/'s281'),g,'Q')
    a=defaultdict(list)
    for v in f:a[v.person].append(v)
    for p,F in sorted(a.items()):yield p,sorted(F,key=lambda r:r.trial)


def evaluate_person(g,p,F):
    rows=[]
    key=[f.stream for f in F]
    wave=None
    if g in LCD:
        with np.load(BASE/'s378out'/g/('%02d.npz'%p))as a:
            ids=[list(a['key']).index(t)for t in key]
            q,_=route(a['flash'][ids],a['ids'][ids],4)
            wave=q.mean(1)
            assert np.array_equal(a['answer'][ids],[f.cue-1 for f in F])
    for ix,view in enumerate(['real','clock','disjoint']):
        z,rank=load(F,view,[402,list(LAG).index(g),int(p),ix])
        model={h:forms(z,LAG[g],h) for h in ['signed','odd']}
        if wave is not None and view=='real':model['linear']=(wave,wave)
        for by in (['cue','first'] if g=='BS'else ['cue']):
            y=np.array([f.cue if by=='cue'else f.digits[0]for f in F])-1
            for u in sorted(set(y)):
                I=np.flatnonzero(y==u)
                if len(I)<2:continue
                for h,(X,Y) in model.items():
                    for r in cross(X[I],Y[I],u,h=='linear'):
                        rows.append(dict(g=g,person=p,view=view,by=by,model=h,rank=rank,identity=u,**r))
    return rows


def summary():
    d=pd.concat([pd.read_csv(OUT/(g+'.csv')) for g in LAG])
    out=[];changes=[]
    keys=['diagonal','mixed','difference','margin_diagonal','margin_mixed','margin_change']
    for g in [*LAG,'LCD']:
        h=d[d.g.isin(LCD)if g=='LCD'else d.g==g]
        for (by,model,mix,v),a in h.groupby(['by','model','mixing','view']):
            meta=dict(g=g,by=by,model=model,mixing=mix,view=v)
            u=a[keys].multiply(a.n,axis=0).groupby([a.g,a.person]).sum().divide(a.groupby(['g','person']).n.sum(),axis=0)
            I=idx(g,u.index.get_level_values('g'),seed=402)
            for key in keys:
                q=u[key].to_numpy()
                out.append(dict(**meta,stat=key,people=len(q),blocks=int(a.n.sum()),combinations=int(a.combinations.sum()),
                    max_identity_error=a.identity_error.max(),positive=int((q>1e-9).sum()),negative=int((q< -1e-9).sum()),
                    **interval(q,I)))
            if v=='real'and mix=='all_different':
                changes.append(dict(**meta,blocks=a.n.sum(),**u.mean().to_dict()))
    tab(402,'scores',out);tab(402,'main',changes)
    print(pd.DataFrame(changes).query("g in ['LCD','BS']").round(6).to_string(index=False))


def run(g):
    OUT.mkdir(exist_ok=True)
    d=pd.DataFrame([r for p,F in people(g)for r in evaluate_person(g,p,F)])
    d.to_csv(OUT/(g+'.csv'),index=False)
    print(g,'max algebra discrepancy',d.identity_error.max(),flush=True)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='summary':summary()
        else:run(arg)
