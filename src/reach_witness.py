"""S97. Realize the relaxed clock using nonnegative sensor amplitudes.
Existing S93 bounds are not refitted. Extra support only deals with a beneficial clamp.
"""
from math import hypot,sqrt,copysign
import numpy as np
from reachability import H,BORDER,FACE,HALF,RADIUS,EXTENT,NEAR,clocks,vertical

def _pair(u,v):
    # Desired difference R-L and sum R+L.
    if v<abs(u)-2.e-11*max(abs(u),abs(v),1.):raise ValueError('Infeasible displacement')
    return max(0.,.5*(v-u)),max(0.,.5*(v+u))

def _top(a,b,x,y):
    """Point in top goal reachable in one straight segment from its free-drift ending (x,y).
    Losing horizontal displacement dx costs a|dx| of scaled height.
    Minimize b*y_min(u) + a*abs(u-x). On the arc y_min increases convexly.
    The point where b*dy_min/du=a is .25+.05*a/hypot(a,b).
    """
    arg=HALF+RADIUS*a/hypot(a,b)
    u=copysign(min(abs(x),arg),x)
    v=FACE-sqrt(max(0.,RADIUS**2-max(0.,abs(u)-HALF)**2))
    space=y-v-abs(x-u)*a/b
    if space<-2.e-13:return None
    # Use available extra height for a strict contact, never enlarge a target.
    return u,v+max(0.,min(FACE-v,.5*space))

def _corner(a,b,m,c,n):
    """Drift to the side wall, lose horizontal displacement, ascend, then enter the upper goal."""
    x=y=0.
    for _ in range(n-1):
        x=min(BORDER,max(-BORDER,x-m*H/a))
        y=min(BORDER,y+c*H/b)
        if min(hypot(max(FACE-abs(x),0.),max(abs(y)-HALF,0.)),
               hypot(max(FACE-abs(y),0.),max(abs(x)-HALF,0.)))<=RADIUS:return None
    dest=_top(a,b,x-m*H/a,y+c*H/b)
    if dest is None:return None
    u,v=dest
    final=_pair(m+a*(u-x)/H,c-b*(v-y)/H)
    return [(0.,0.)]*(n-1)+[final]

def xy(mu,sd,direction,lo,hi,straight,cap=151):
    """Given one S93 row and target code, return (amplitudes, type).
    This routine is independent of the trial length, target request and recorded signals.
    """
    a,b=map(float,sd);m,c=map(float,mu);c=-c
    if lo>cap:return [],'censored'
    if lo<hi and direction==3:
        path=_corner(a,b,m,c,int(lo))
        if path is not None:return path,'corner'
    if hi>cap:return [],'unresolved'
    n=int(hi)
    def segment(x,y,t):return [_pair(m+a*x/(t*H),c-b*y/(t*H))]*t
    if direction==4:return segment(0.,-FACE,1),'direct'
    if direction==3:
        x,y=_top(a,b,-n*H*m/a,n*H*c/b)
        return segment(x,y,n),'direct'
    if direction not in (1,2):raise ValueError('Unknown direction')
    d=1 if direction==1 else -1
    norm=hypot(a,b)
    if hi==straight:
        x=FACE-RADIUS*a/norm;y=-HALF-RADIUS*b/norm
        slack=n*H*c-b*y-abs(d*a*x+n*H*m)
        x+=max(0.,min(FACE-x,slack/(2*a)))
        return segment(d*x,y,n),'direct'
    k=n-1
    if d*m<=0:
        x0=BORDER
        dx=-k*H*m/a
        space=-BORDER+k*H*c/b+EXTENT
        y=-EXTENT+max(0.,min(RADIUS,.5*space))
    else:
        y=max(-EXTENT,min(-HALF-RADIUS*b/norm,-BORDER+k*H*c/b))
        x=FACE-sqrt(max(0.,RADIUS*RADIUS-(y+HALF)**2))
        slack=BORDER*(a-b)+k*H*(c-d*m)-a*x-b*y
        x+=max(0.,min(FACE-x,slack/(2*a)))
        x0=min(BORDER,x+k*H*d*m/a)
        dx=d*(x-x0)
    start=segment(d*x0,-BORDER-abs(m*H+d*a*x0)/b,1)
    return start+segment(dx,y+BORDER,k),'bottom'

def ud(mu,sd,code,n,cap=151):
    if n>cap:return [],'censored'
    n=int(n)
    if code not in (1,2):raise ValueError('Bad direction')
    y=-FACE if code==2 else NEAR+max(0.,min(RADIUS,.5*(-n*H*mu/sd-NEAR)))
    return [_pair(0.,-mu-sd*y/(n*H))]*n,'direct'

def available(mu,sd,cap=151):
    """For each direction return earliest tick, latest guaranteed tick, witness and construction.
    A tick above the cap is a single category. A witness refers to the relaxed controller only.
    """
    mu=np.atleast_1d(np.asarray(mu,float));sd=np.atleast_1d(np.asarray(sd,float))
    if mu.shape!=sd.shape or mu.ndim!=1 or len(mu) not in [1,2]:raise ValueError('Bad shape')
    if len(mu)==1:
        q=vertical(mu,sd,cap)[0]
        return [(int(n),int(n),*ud(mu[0],sd[0],j+1,n,cap)) for j,n in enumerate(q)]
    q=clocks(mu[None],sd[None],cap)
    out=[]
    for j,(l,h,z) in enumerate(zip(q.lower[0],q.upper[0],q.straight[0],strict=True)):
        witness,t=xy(mu,sd,j+1,l,h,z,cap)
        out.append((int(l),len(witness) if witness else int(h),witness,t))
    return out
