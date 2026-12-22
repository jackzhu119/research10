"""S177. Compare a sign-free phase projection with matching delayed controls."""
import numpy as np
from phase_balanced import PhaseBalanced
from marginal_reference import Marginal,Pool
from native_signal import History,DEFAULT
from reference_race import finish
from address_effect import preference

MODELS=['native','proposed','pool','marginal','hold_pool','hold_marginal','uniform','separate']

def auxiliary(past,L):
    """Evaluate both alternatives on exactly the same pair clock."""
    remain=T=min(2*L,sum(len(v) for v in past))
    total=np.zeros((2,2))
    for i in range(len(past)-2,-1,-2):
        a,b=past[i:i+2];d=len(a)+len(b);R=min(d,remain)
        for v in (a,b):
            w=np.array([v,v*v])
            total[0]+=R*w.mean(1)
            k,r=divmod(len(v)*R,d)
            z=w[:,len(v)-k:].sum(1)*d
            if r:z=z+w[:,len(v)-k-1]*r
            total[1]+=z/len(v)
        remain-=R
        if not remain:break
    mu,t=(total/(2*T)).T
    sd2=t-mu*mu
    if min(sd2)<=0:raise ArithmeticError('Degenerate pair')
    return np.stack([mu,np.sqrt(sd2)],1)

def delayed(x,L):
    """All unlabeled candidates are constructed here. Observe before ingest."""
    a=PhaseBalanced(L,DEFAULT[:1]);u=Pool(2*L,DEFAULT[:1]);v=Marginal(2,L,DEFAULT[:1])
    past=[]
    for i,w in enumerate(x):
        if i>=2:
            pool,balanced=u.affine()[0],v.affine()[0]
            if not i%2:
                first=a.affine()[0];cf=pool;cm=balanced;alt=auxiliary(past,L)
            now=a.affine()[0]
            assert np.array_equal(first,now)
            yield np.stack([now,pool,balanced,cf,cm,*alt])
        past.append(w)
        for z in [a,u,v]:z.consume(w[:,None])

def known(x,y,L):
    s=History(length=L)
    for i,w in enumerate(x):
        if i>=2:yield s.affine()
        s.observe(int(y[i]),w)

def evaluate(x,L,speed,y,edge,cap):
    end=len(x)//2*2
    x=x[:end]
    states=list(delayed(x,L));actual=list(known(x,y,L))
    for i,(a,b) in enumerate(zip(states,actual,strict=True),2):
        states=np.vstack([b,a])
        t,d=finish(x[i],speed,states.T,cap)
        target=y[i]+1
        for k,model in enumerate(MODELS):
            sign=1-2*int(y[i])
            yield dict(slot='second' if i%2 else 'first',pair=i//2+1,method=model,
                violation=int(y[i]==y[i^1]),mu=states[k,0],scale=states[k,1],
                absolute=(abs(states[k,0]-(x[i].mean()+x[i+1].mean())/2) if i%2==0 else np.nan),
                correct=.5*(1+sign*np.sign(x[i][0]-states[k,0])),
                preference=preference(t[[k,0]],d[[k,0]],target),
                joint=int(d[k]==edge[i] and d[k]>=0 and min(t[k],len(x[i]))==len(x[i])),
                early=int(d[k]>0 and t[k]<len(x[i])),hit=int(d[k]==target),possible=int(d[k]==target or d[k]<0))
