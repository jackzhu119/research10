"""S93. Time intervals for an amplitude-relaxed controller.

The inputs to this module are only pre-trial moments. Allow arbitrary nonnegative
L,R every tick. With a,b the horizontal/vertical SD, m the horizontal mean and
-c the vertical mean, a*dx=h*(R-L-m), b*dy=h*(c-R-L) before clipping. Thus
b*dy+abs(a*dx+h*m)<=h*c. Conversely every displacement satisfying this inequality
is realizable with L,R>=0. This says nothing about realizability by an EEG stream.
Time cap+1 is a single right-censored category; no biological reachability claims.
"""
from dataclasses import dataclass
import numpy as np

H=1./75.
# Widths in centered units of a full screen, same as contact.py.
BORDER=.45
FACE=.42
HALF=.25
RADIUS=.05
NEAR=FACE-RADIUS
EXTENT=HALF+RADIUS
# Scale every row by the maximum physical coefficient before floating-point operations.
EPS=128*np.finfo(float).eps

@dataclass
class Clock:
    lower:np.ndarray
    upper:np.ndarray
    straight:np.ndarray

def _coeff(mu,sd):
    mu=np.asarray(mu,float);sd=np.asarray(sd,float)
    if mu.shape!=sd.shape or mu.ndim!=2 or mu.shape[1]!=2:raise ValueError('Expected (n,2) moments')
    if not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd<=0):raise ValueError('Invalid moments')
    scale=np.maximum(np.max(abs(mu),axis=1),sd.max(1))[:,None]
    a,b=(sd/scale).T
    m,c=(mu/scale).T;c=-c
    if np.any(abs(m)>c+EPS):raise ValueError('Requires the same nonnegative sample measure for X,Y')
    return a[:,None],b[:,None],m[:,None],np.maximum(c,abs(m))[:,None]

def _initial(ok):
    # A trial either has a witness before the cap, or receives cap+1.
    return np.where(ok.any(1),1+np.argmax(ok,axis=1),ok.shape[1]+1)

def _width(v):
    """Half-width of the top contact set at y=v, v>=.37."""
    return HALF+np.sqrt(np.maximum(0.,RADIUS**2-np.maximum(0.,FACE-v)**2))

def _left(v):
    """Nearest horizontal contact at height v between -.30 and -.25."""
    return FACE-np.sqrt(np.maximum(0.,RADIUS**2-np.maximum(0.,-v-HALF)**2))

def _opposite(a,b,r,t,Y):
    # After last clamp to d*x=-.45 at j, q_j<=min(.45*b,j*h*c)-.45*a.
    # Later unhelpful clamps cannot increase q any faster than r per step.
    q=np.minimum(BORDER*b,Y)-BORDER*a
    return t*r+np.maximum.accumulate(q-t*r,axis=1)

def _horizontal(a,b,m,c,t,d):
    """For right or left multiply x,m by d. Favorable support q=a*d*x+b*y."""
    e=d*m;r=H*(c-e);Y=H*t*c
    q=FACE*a-HALF*b-RADIUS*np.hypot(a,b)
    # q is attained at (.42,-.25)-.05*(a,b)/hypot(a,b).
    # At that point the other support is negative and imposes no constraint.
    direct=t*r+EPS>=q
    opp=_opposite(a,b,r,t,Y)+EPS>=q
    # Last clamp to y=-.45 cannot occur earlier than tick 1. Its maximal q is
    # .45*(a-b); use all t-1 remaining increments for the upper envelope.
    y_cap=-BORDER+H*(t-1)*c/b
    y_star=-HALF-RADIUS*b/np.hypot(a,b)
    y=np.clip(np.minimum(y_cap,y_star),-EXTENT,-HALF)
    need=a*_left(y)+b*y
    bottom=(y_cap+EPS>=-EXTENT)&(need<=BORDER*(a-b)+(t-1)*r+EPS)
    # The bottom bound is attainable. If e<=0, start at the outside corner
    # and drift up, ignoring any extra outward displacement. Otherwise start
    # at x0=min(.45, x+(t-1)*h*e/a), then use a straight segment to (x,y).
    # Neither leg crosses the down target because x>=.37 at each tick.
    feasible=direct|bottom
    return _initial(feasible|opp),_initial(feasible),_initial(direct)

def _vertical(a,b,m,c,t):
    """The tighter of the two supports uses d=sign(m)."""
    r=H*(c-abs(m));Y=H*t*c
    # y>=.37 and q>=b*y-a*width(y), regardless of left-right asymmetry.
    # Choose the minimizing y accessible under the vertical speed ceiling.
    y0=FACE-RADIUS*b/np.hypot(a,b)
    y=np.maximum(NEAR,np.minimum(Y/b,y0))
    cost=b*y-a*_width(y)
    high=Y+EPS>=NEAR*b
    # With no helpful clipping, choose x opposite to m at its natural drift
    # or at the edge of the goal if narrower. Both support tests hold.
    direct=high&(cost<=t*r+EPS)
    opp=high&(cost<=_opposite(a,b,r,t,Y)+EPS)
    y_cap=-BORDER+H*(t-1)*c/b
    yb=np.maximum(NEAR,np.minimum(y_cap,y0))
    bottom=(y_cap+EPS>=NEAR)&(b*yb-a*_width(yb)<=BORDER*(a-b)+(t-1)*r+EPS)
    return _initial(direct|opp|bottom),_initial(direct),_initial(direct)

def clocks(mu,sd,cap=151):
    """Columns: right, left, up, down. One row per controller state."""
    if type(cap)!=int or cap<1:raise ValueError('Need positive integer cap')
    a,b,m,c=_coeff(mu,sd)
    t=np.arange(1,cap+1,dtype=float)[None,:]
    down=np.ones(len(m),dtype=int)
    values=[_horizontal(a,b,m,c,t,d) for d in (1,-1)]
    values.extend([_vertical(a,b,m,c,t),(down,down,down)])
    res=Clock(*(np.column_stack(v) for v in zip(*values,strict=True)))
    assert (res.lower<=res.upper).all() and (res.upper<=res.straight).all()
    return res

def vertical(mu,sd,cap=151):
    mu=np.asarray(mu,float);sd=np.asarray(sd,float)
    if mu.ndim!=1 or mu.shape!=sd.shape or np.any(mu>0) or np.any(sd<=0) or not np.isfinite(mu+sd).all():
        raise ValueError('Bad UD parameters')
    up=_initial(-mu[:,None]/sd[:,None]*(H*np.arange(1,cap+1))+EPS>=NEAR)
    return np.column_stack([up,np.ones(len(up),int)])

def witness(mu,sd,side,cap=151):
    """Return constructive nonnegative L,R values for the relaxed upper clock or None.
    Validate by replaying *every* step including intermediate target contacts.
    """
    if side not in (1,2,3,4):raise ValueError('Bad side')
    mu=np.asarray(mu,float);sd=np.asarray(sd,float)
    clock=clocks(mu[None],sd[None],cap)
    n=int(clock.upper[0,side-1])
    if n>cap:return None
    a,b=sd;m,c=mu;c=-c
    def inverse(dx,dy,k):
        u=m+a*dx/(k*H);v=c-b*dy/(k*H)
        pair=np.array([(v-u)/2,(v+u)/2])
        if np.min(pair)<-2.e-10*max(a,b,c):raise ArithmeticError('No constructive support')
        return np.broadcast_to(np.maximum(0.,pair),(k,2)).copy()
    if side==4:return inverse(0.,-FACE,1)
    if side==3:
        y=min(FACE-RADIUS*b/np.hypot(a,b),n*H*c/b)
        x=-np.sign(m)*min(_width(max(y,NEAR)),n*H*abs(m)/a)
        return inverse(x,y,n)
    d=1 if side==1 else -1
    if n==clock.straight[0,side-1]:
        return inverse(d*(FACE-RADIUS*a/np.hypot(a,b)),-HALF-RADIUS*b/np.hypot(a,b),n)
    k=n-1
    if d*m<=0:
        x0=BORDER
        # Use no raw difference. Clipping prevents the natural outward drift
        # from leaving the screen. Specify desired velocity before clipping.
        dx=-k*H*m/a
        y=-EXTENT
    else:
        y=max(-EXTENT,min(-HALF-RADIUS*b/np.hypot(a,b),-BORDER+k*H*c/b))
        x=_left(y)
        x0=min(BORDER,x+k*H*d*m/a)
        dx=d*(x-x0)
    # Choose enough raw amplitude sum to reach or pass the lower saturation limit.
    first=inverse(d*x0,-BORDER-abs(m*H+d*a*x0)/b,1)
    return np.vstack([first,inverse(dx,y+BORDER,k)])
