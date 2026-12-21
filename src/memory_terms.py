"""S125. Three exact operations in a truncated, balanced two-sign reference.

Each history contains powers 1 and 2 of observed samples. In a partially
occupied bank a pending write contributes zero to both sums. The denominator
still includes the pending slot. The union uses neither pending correction
nor sign equalization. No stimulus information is used for G or P.
"""
import numpy as np
from marginal_reference import raw

STATES=('empty','single','early','mixed','mature')
TERMS=('retain','imbalance','pending')

def moments(packets,labels,coordinate,axis,capacity,start):
    """Return prior B, P, their additive decomposition, state and audit fields."""
    n=np.array(list(map(len,packets)));L=capacity
    y=np.asarray(labels)-1
    if len(n)!=len(y) or not (n>0).all() or L<2:raise ValueError('Bad packet sequence')
    eligible=y//2==axis
    h=np.r_[0,np.cumsum(eligible*n)[:-1]]
    active=np.r_[0,np.cumsum(eligible)[:-1]]
    z=np.concatenate([a[:,coordinate] for a in packets])[np.repeat(eligible,n)]
    idx=np.repeat(y[eligible]%2,n[eligible])
    w=np.stack((z,z*z),axis=1)
    sel=np.arange(len(z))
    counts=[];sums=[];pending=[];timestamps=[];prefix=[]
    for k in [0,1,2]:
        i=sel if k==2 else np.flatnonzero(idx==k)
        a=w[i];t=np.searchsorted(i,h)
        c=2*L if k==2 else L
        u=np.maximum(0,t-c)
        cs=np.vstack((np.zeros(2),a.cumsum(0)))
        counts.append(t-u);sums.append(cs[t]-cs[u])
        pending.append(np.vstack((np.zeros(2),a))[t]*((t<c)&(t>0))[:,None])
        timestamps.append(i);prefix.append(cs)
    c=np.stack(counts,1)
    s=np.stack(sums,1)
    o=np.stack(pending,1)
    sides=(c[:,:2]>0).sum(1)
    full=(c[:,:2]==L).sum(1)
    state=np.select([sides==0,sides==1,full==0,full==1],[0,1,2,3],default=4)
    div=c.clip(min=1)[:,:,None]
    avg=s/div
    average=lambda a:a[:,:2].sum(1)/sides.clip(min=1)[:,None]
    balanced=average((s-o)/div)
    pooled=(s[:,2]-o[:,2])/div[:,2]
    balanced[state==0]=pooled[state==0]=raw(np.array([start]))[0]
    union=s[:,:2].sum(1)/c[:,:2].sum(1).clip(min=1)[:,None]
    retain=union-avg[:,2]
    imbalance=((c[:,1]-c[:,0])/(2*c[:,:2].sum(1).clip(min=1)))[:,None]*(avg[:,0]-avg[:,1])
    imbalance[sides<2]=0.
    delta=o[:,2]/div[:,2]-average(o/div)
    assert (delta[state==4]==0).all() and (imbalance[state==4]==0).all()
    no_loss=(c[:,:2].sum(1)==h)
    check=np.max(abs(retain[no_loss])/(1+abs(union[no_loss])))
    retain[no_loss]=0.
    swapped=np.zeros(len(h),int)
    # Independent replacement construction: only look at which samples in
    # [h-2L,h) are surplus and which earlier samples of the other sign replace them.
    j=np.flatnonzero(state==4)
    if len(j):
        left=h[j]-2*L
        histogram=np.r_[0,np.cumsum(idx==0)]
        excess=histogram[h[j]]-histogram[left]-L
        swapped[j]=abs(excess)
        for sign in (0,1):
            take=(excess>0) if sign==0 else (excess<0)
            q=j[take]
            if not len(q):continue
            length=swapped[q]
            out=np.searchsorted(timestamps[sign],left[take])
            add=np.searchsorted(timestamps[1-sign],left[take])
            assert (add>=length).all()
            change=prefix[1-sign][add]-prefix[1-sign][add-length]-(prefix[sign][out+length]-prefix[sign][out])
            check=max(check,np.max(abs(change/(2*L)-retain[q])/(1+abs(union[q]))))
        tied=j[excess==0]
        if len(tied):
            check=max(check,np.max(abs(retain[tied])/(1+abs(union[tied]))))
            retain[tied]=0.
    terms=np.stack([retain,imbalance,delta],1)
    # Includes single-sided states where balancing is absent.
    error=np.max(abs(balanced-pooled-terms.sum(1))/(1+abs(balanced)+abs(pooled)))
    if max(check,error)>1e-9:raise ArithmeticError((check,error))
    return balanced,pooled,terms,state,active,swapped,check,error

def displacement(x,slope,b,p,terms,g):
    """Symmetric discrete product rule followed by clipping's exact secant."""
    def apply(m):
        var=m[:,1]-m[:,0]**2
        if not (var>0).all():raise ArithmeticError('Singular ordinary state')
        sd=np.sqrt(var)
        return slope*(x-m[:,0])/sd,sd
    clip=lambda y:np.clip(y,-1842.75,1842.75)
    ub,sb=apply(b);up,sp=apply(p)
    ug=slope*(x-g[:,0])/g[:,1]
    movement=clip(ub)-clip(up)
    distance=abs(movement);g_error=abs(clip(ub)-clip(ug))
    mu=b[:,0]+p[:,0]
    dm=terms[:,:,0];dv=terms[:,:,1]-mu[:,None]*dm
    velocity=slope*(-.5*(1/sb+1/sp)[:,None]*dm-((x-.5*mu)/(sb*sp*(sb+sp)))[:,None]*dv)
    factor=np.divide(movement,ub-up,out=np.zeros_like(ub),where=ub!=up)
    # Coincident continuous inputs in the interior retain cancelling terms.
    factor[(ub==up)&(abs(ub)<1842.75)]=1.
    effects=factor[:,None]*velocity
    gap=abs(effects.sum(1)-movement)
    if np.max(gap)>1.e-5:raise ArithmeticError(np.max(gap))
    return distance,g_error,effects*np.sign(movement)[:,None],abs(effects),gap
