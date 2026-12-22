"""S175. A stationary counterexample and the empirical omitted-write comparison.

With one nonempty bank per sign and no pending zeros, constant drives
b+s*a have equal-weight center b. A true write leaves both means intact.
In the opposite bank the fraction of changed samples is
c = min(L,n)/min(L,h_opposite+n), and each changes its value by 2*s*a.
Hence the equal-bank center moves by c*s*a. The pending rule subtracts
P = sum_{nonfull signs}(last sample / size) / 2 from each complete
center. The observed center change is its complete change + P_old-P_new.
This counterexample does not rely on any distributional assumption.
"""
from fractions import Fraction
from itertools import product
import numpy as np
from address_effect import candidate,preference
from paired_feedback import first_images
from reference_race import finish

def validate():
    cases=full=partial=0
    def location(b,L):
        a=sum(Fraction(sum(v),len(v)) for v in b)/2
        p=sum((Fraction(v[-1],len(v)) for v in b if len(v)<L),Fraction())/2
        return a,p
    for L in range(2,13):
        for h,k,n,(b,a),s in product(range(1,L+1),range(1,L+1),range(1,2*L+1),
                                     [(0,1),(-7,3),(9,4)],[-1,1]):
            m=[(b+s*a,)*h,(b-s*a,)*k];v=(b+s*a,)*n
            r=[(m[0]+v)[-L:],m[1]];f=[m[0],(m[1]+v)[-L:]]
            (u,P),(t,U),(g,V)=[location(x,L) for x in [m,r,f]]
            c=Fraction(min(L,n),min(L,k+n))
            assert u==t==b and g-u==c*s*a
            assert (t-U)-(u-P)==P-U
            assert (g-V)-(u-P)==c*s*a+P-V
            assert s*(g-t)>0
            cases+=1;full+=h==k==L;partial+=(V!=U)
    return dict(cases=cases,both_full=full,distinct_pending=partial)

def state(q,L):
    a=[v for v in q if len(v)]
    v=np.array([[z.sum(),z@z] for z in a])
    correct=np.array([[z[-1],z[-1]**2] if len(z)<L else [0.,0.] for z in a])
    counts=np.array([len(z) for z in a])[:,None]
    u,w=((v-correct)/counts).mean(0)
    return u,np.sqrt(w-u*u),(v/counts).mean(0)[0]

def intervention(banks,packet,prev,L):
    states=[state(banks,L)]
    for k in [prev,1-prev]:
        new=list(banks);new[k]=np.concatenate([banks[k],packet])[-L:]
        states.append(state(new,L))
    return np.array(states).T

def assess(x,L,speed,y,edge,cap):
    banks=[np.array([]),np.array([])]
    for i in range(2,2*(len(x)//2)):
        k=y[i-2];banks[k]=np.concatenate([banks[k],x[i-2]])[-L:]
        if i%2==0:continue
        m,sd,unmasked=intervention(banks,x[i-1],y[i-1],L)
        s=1-2*int(y[i-1]);q=1-2*int(y[i])
        size=np.array(list(map(len,banks)))
        stage='empty' if not size.min() else ['neither','one','both'][int((size==L).sum())]
        scale=speed*.5*(1/sd[1]+1/sd[2])
        r,f=s*scale*(m[0]-m[1:])
        u,v=s*scale*(unmasked[0]-unmasked[1:])
        theta=np.stack([m,sd])
        a=np.clip(s*speed*(m[0]-m[1:])/sd[1:],-1842.75,1842.75)
        d=first_images(theta,x[i][0],speed)
        t,w=finish(x[i],speed,theta,cap)
        first=q*np.sign(d-2047.5)
        yield dict(pair=1+i//2,phase=stage,R=r,F=f,R_unmasked=u,F_unmasked=v,
             R_pending=r-u,F_pending=f-v,relative=(r-f)*.5,clip_R=a[0],clip_F=a[1],
             real_previous=int(r>0),flipped_previous=int(f>0),real_direction=.5*(first[1]-first[0]),
             flip_direction=.5*(first[2]-first[0]),real_race=preference(t[[1,0]],w[[1,0]],y[i]+1),
             flip_race=preference(t[[2,0]],w[[2,0]],y[i]+1))
