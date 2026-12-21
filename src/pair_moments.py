"""S143. No labels, only the two arrivals and a supplied source orientation.

Write the two class means as b +/- delta. In arbitrary presentation order
d=(X-Y)/2 and m=(X+Y)/2. Their second moments are insensitive to permutation.
With independent draws conditional on class, E[dd.T] = delta delta.T + V
and Cov(m)=V, with V=(S1+S2)/4. For independent pairs the Bessel-corrected
sample covariance gives an unbiased estimate of the second term. Correlated
within-pair offsets add their covariance to the latter, changing the result.
Nothing resolves which class is which from equal-proportion bags alone.
"""
import numpy as np

def moments(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if not (x.ndim==2 and x.shape==y.shape and len(x)>=2 and np.isfinite([x,y]).all()):raise ValueError
    d=(x-y)*.5;m=(x+y)*.5;mu=m.mean(0)
    D=d.T@d/len(d);H=m-mu
    return mu,D,D-H.T@H/(len(x)-1)

def axis(matrix,w):
    # Orientation is fixed by the source. Ties use the full top eigenspace.
    val,v=np.linalg.eigh(matrix)
    sub=v[:,val==val[-1]]
    return sub@(sub.T@w)

def directions(x,y,w):
    _,D,B=moments(x,y)
    _,__,P=moments(x,np.roll(y,1,axis=0))
    return {'eigen':axis(B,w),'apply':B@w,'uncorrected':axis(D,w),'broken':axis(P,w)}

def predict(x,w,groups):
    x=np.asarray(x,float);w=np.asarray(w,float)
    if not (x.ndim==2 and w.shape==(x.shape[1],) and np.isfinite(x).all() and np.isfinite(w).all()):raise ValueError
    groups=list(groups)
    if any(not len(g) for g in groups) or not np.array_equal(np.concatenate(groups),np.arange(len(x))):
        raise ValueError('Not a chronological partition')
    n=len(x);slot=np.zeros(n,int)
    raw=x@w
    out={k:raw.copy() for k in ('single','pair','center','eigen','apply','uncorrected','broken')}
    for g in groups:
        slot[g]=np.arange(len(g))
        for j in range(0,len(g),2):
            f=g[j];first=g[:j:2];second=g[1:j:2]
            prev=x[first];other=x[second]
            if j:out['center'][f]=raw[f]-(.5*(prev+other)).mean(0)@w
            u=(x[f]-(.5*(prev+other)).mean(0)) if j else x[f]
            methods=directions(prev,other,w) if j>=4 else dict.fromkeys(('eigen','apply','uncorrected','broken'),w)
            for k,vec in methods.items():out[k][f]=u@vec
            if j+1<len(g):
                t=g[j+1]
                out['pair'][t]=out['center'][t]=raw[t]-raw[f]
                for k,vec in methods.items():out[k][t]=(x[t]-x[f])@vec
    return out,slot

def decompose(head,margins,beta=None):
    if head=='ea_mdm':
        h=np.asarray(margins,float)
        if h.ndim!=2 or h.shape[1]!=4:raise ValueError
        w=np.ones(4)*.25
        v=np.diff(h*np.arange(1,5),axis=1,prepend=0.)
        np.testing.assert_allclose(v@w,h[:,-1],atol=1.e-11,rtol=1.e-12)
    elif head=='core':
        x=np.asarray(margins,float)
        if x.ndim!=2 or x.shape[1]!=60 or beta is None:raise ValueError
        v=(x*beta).reshape(len(x),3,5,4).sum((1,2));w=np.ones(4)
        np.testing.assert_allclose(v@w,x@beta,atol=1.e-11,rtol=1.e-12)
    else:raise ValueError
    return v,w
