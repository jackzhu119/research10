"""S161. Single pulse in a four-edge cycle, with no calibration or labels.

If means are (a+b,a,a+b,a)+c e_j with c>=0, the two minima recover
a+b and a exactly. The sign is reversed after any odd circular shift.
This identification uses population moments, not finite-sample unbiasedness.
"""
import numpy as np

def components(d):
    """Rows of four consecutive residue means, arbitrary leading dimensions."""
    d=np.asarray(d,float)
    if d.shape[-1]!=4 or not np.isfinite(d).all():raise ValueError
    a,b=d[...,::2],d[...,1::2]
    return dict(equal=a.mean(-1)-b.mean(-1),lower=a.min(-1)-b.min(-1),
           high=a.max(-1)-b.max(-1),even_spread=np.ptp(a,axis=-1),
           odd_spread=np.ptp(b,axis=-1))

def distances(x):
    x=np.asarray(x,float)
    if x.ndim<2 or not np.isfinite(x).all():raise ValueError
    return (np.diff(x,axis=-2)**2).sum(axis=-1)

def diagnose(x):
    """Local estimates for fixed length cropped observations only."""
    d=distances(x)
    if d.shape[-1]%4 or d.shape[-1]<4:raise ValueError('need 4m+1 observations')
    means=d.reshape(*d.shape[:-1],-1,4).mean(axis=-2)
    return components(means)

def crops(x):
    m=4*((x.shape[-2]-4)//4)
    if m<4:raise ValueError
    return np.stack([x[...,j:j+m+1,:] for j in range(4)],axis=-3)

def evaluate(z):
    """Evaluate the four externally known crop origins after prediction."""
    if z.shape[-1]!=4:raise ValueError
    return (np.sign(z)*np.array([1,-1,1,-1])+1)*50

def synthetic(seed=206121,iterations=4000):
    """Stationary AR noise, context held in blocks and real order violations."""
    rng=np.random.default_rng(seed)
    for name,s,c,rho,period in [('null',0,0,0,4),('ar',0,0,.75,4),
             ('context_only',0,1,.5,4),('pairs',1,0,.5,4),('both',1,1,.5,4),
             ('two_pulses',1,1,.5,2)]:
        n=72;dim=6
        noise=rng.standard_normal((iterations,n,dim))
        for j in range(1,n):
            noise[:,j]=noise[:,j-1]*rho+noise[:,j]*np.sqrt(1-rho*rho)
        context=np.repeat(rng.standard_normal((iterations,n//period,dim)),period,axis=1)
        y=rng.choice([-1.,1.],(iterations,n//2,1))*np.array([1.,-1.])
        x=noise+c*context;x[:,:,0]+=s*y.reshape(iterations,n)
        d=diagnose(crops(x))
        for method in ['equal','lower','high']:
            contrast=(d[method]*[1,-1,1,-1]).mean(-1)
            acc=evaluate(d[method]).mean(-1)
            yield dict(case=name,simulations=iterations,method=method,accuracy=acc.mean(),
                 se=acc.std(ddof=1)/np.sqrt(iterations),target=2*s*s,
                 value=contrast.mean(),value_se=contrast.std(ddof=1)/np.sqrt(iterations))
