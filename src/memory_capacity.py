"""S366. An exact obstruction to finite observable memory.

Let K>=2 and p,q be positive symbol distributions with p != q.
For the S364 infinite-past pair objective W_ij=q_i q_j, no stationary
finite-order Markov process of marginal p attains C. This statement
concerns conditioning on the most recent m actual symbols. It does not
rule out finite precision near-optimality, a continuous state, or a
finite-state hidden generator. The known technical tools here include
stationary Markov extensions, flows, variational concavity and potential
differences. No claim of priority for these tools.

1. Zeros are not an escape. Consider a stationary m-step Markov law
on its recurrent m-letter contexts. Call a state open if its next
symbol distribution has full support. Positive value (always achievable
by iid p) requires open states with positive mass. Retain only emissions
from open states. Their stationary process can be sampled with the
stationary context distribution conditioned on being open and the
return kernel on open states. To see invariance on each recurrent
class, expand the flow equations through all runs of nonopen states,
whose survival probabilities tend to zero in a class with an open
state. Classes without open states make no retained contribution.
Each retained state has a strictly positive conditional pair law:
every first symbol is possible and the next return has an open state
almost surely. When the original conditional pair law was full the
two emissions are consecutive and this law is unchanged. When an
open state could enter a nonopen one its original pair value was zero
and it has now strictly increased. Nonopen states had zero value.

Mix the stationary retained process with weight equal to the original
open mass and constant sequences with weights equal to the discarded
emission frequencies. This restores precisely the original marginal p.
Revealing mixture identity and current retained state can only lower
information by concavity, so the comparison just made is a valid
lower bound. Consequently at an optimum there is no positive-probability
transition from open to nonopen. Starting at any occupied open state,
all m-symbol continuations then have positive probability and are open.
This covers every context. In particular this argument does not extend
the positive-case proof by an unsupported continuity assertion.

2. Necessary potential equation. Take the minimal Markov order m. The
iid case m=0 is strictly suboptimal by S364. Write T_h for the positive
next distribution at context h, and hi for the shifted context after
letter i. Define f(t)=1/sum_j q_j^2/t_j,
 H_h=1/sum_i q_i^2/(T_h(i)*f(T_hi)).
The derivative of the homogeneous conditional pair reward equals
 G(h,i,j)= [H_h q_i q_j/(T_h(i) T_hi(j))]^2
         = l(h,i) [f(T_hi) q_j/T_hi(j)]^2
where l(h,i)=[H_h q_i/(T_h(i) f(T_hi))]^2 >0.

Perturb the stationary (m+2)-letter law in any direction preserving
prefix/suffix flows and single-letter marginal, and use its stationary
(m+1)-order extension. The infinite-past criterion along this curve
is smooth at zero. Its derivative is the direction dotted with G:
group the length-(m+3) masses by (m+1)-history. At zero both the
conditional pair law and its gradient depend only on the last m letters
of the history. Summing out the first letter gives the claimed derivative.
Both perturbation signs are feasible since all words have positive
probability. Thus at any optimum G is a row combination of stationary
flow and last-letter constraints. For e the length-(m+1) context h,i
and ej its shift, some prices a and potential D satisfy
               G(h,i,j) = a_j + D(e) - D(ej).

3. If T_s=q even at one context s, then it is so everywhere. Fix any
incoming e ending in s. For a law mu of the next N+1 letters, N>=m,
let B(mu) be the sum of expected H for N consecutive pair starts,
minus expected total letter prices plus expected final potential.
The final m+1 letters do not depend on the initial e for a given path,
so this is the SAME functional for all incoming contexts. Summing
the potential equation and applying the supporting hyperplane
inequality to f at s and to each conditional H along each path gives
   l(e) f(mu_first) + B(mu) <= D(e)
with equality for the future Markov law from s. More precisely the
first supporting linear term sum_j mu_first(j)*G(e,j) also works in
place of l(e) f(mu_first), with the very same equality. If T_s=q,
that linear term is constant l(e). Thus the continuation from s
maximizes B alone and simultaneously maximizes f at 1. Applied to
any other incoming e' with l(e')>0 the bound with equality shows
the continuation from e' must also maximize f. Equality in weighted
Cauchy forces T=q. This contradicts p!=q.

4. Therefore at every state the vector [f(T_s) q_j/T_s(j)]^2 has
at least two distinct components. Compare any two m-letter contexts
h and h' with the same last m-1 symbols. For each i their daughter
is the same. The potential equation says G(h,i,j)-G(h',i,j) is
independent of j, since ej=e'j. Thus l(h,i)=l(h',i) for each i.
Taking positive square roots gives H_h/T_h(i)=H_h'/T_h'(i) for all i.
Normalization forces identical transitions, contradicting minimal m.

5. Every finite-past relaxation C_m strictly exceeds C. For this last
part alone take an arbitrary two-sided stationary optimum, allowing
infinite memory. Section 1 applies with the full observed past as
state. For precision, let A be the event that the conditional next
letter law given the past has all entries positive. The return map
to A preserves the conditional law on A: partition A by first return
time and shift each part by that time. These images partition A up
to null sets by recurrence in both directions. The entire retained
past is a function of the original past. Revealing the latter at
each retained time therefore gives a valid lower bound. Given any
first emission with positive probability the next return occurs
almost surely, and every possible second letter has strictly positive
conditional probability there. This follows also by summing over
possible return times, since openness is measurable before emission.
The constant-sequence repair then shows P(A and next time outside A)
must be zero. By stationarity A is invariant modulo null sets, and
has positive probability because C>0. Conditional on this component
all finite words have positive probability by induction (membership
in A is measurable from the past). Every finite-history pair law thus
has full support, including if the optimum mixes with another component.
If C_m=C then Jensen is equality conditional on each m-past. At an
interior distribution the homogeneous supporting hyperplane of H
touches the probability simplex only at that distribution, by strict
Cauchy equality and a strictly positive gradient on the boundary
comparison. Hence the infinite-past pair law is already determined by
the last m letters. This would be an m-step Markov optimum, impossible.
The numerical programs bound C by a stationary extension from below
and a checked conic witness from above, independently of strictness.
"""
import numpy as np
import pandas as pd
from itertools import product
from overlap_capacity import flow,tensor,reward,first_order,markov
from assignment_cones import stationary_problem,flow_constraints
from measure_source import ROOT

def word_law(T,m,d):
    n,k=T.shape
    if n!=k**m or d<m or m<1:raise ValueError('memory')
    adj=np.zeros((n,n))
    for i in range(n):adj[i,(i*k+np.arange(k))%n]=T[i]
    v=np.linalg.lstsq(np.vstack([adj.T-np.eye(n),np.ones(n)]),np.r_[np.zeros(n),1],rcond=None)[0]
    assert min(v)>0
    for j in range(m,d):v=(v[:,None]*np.tile(T,(k**(j-m),1))).ravel()
    return v
def gradient_test(T,q,m):
    n,k=T.shape;W=tensor(q,2)
    x=word_law(T,m,m+2)
    J=x.reshape(n,k*k);J/=J.sum(axis=1,keepdims=True)
    g=(reward(J,W)[:,None]*W/J)**2
    x=word_law(T,m,m+2)
    p=x.reshape(k,-1).sum(1)
    A,b=flow_constraints(p,m+2)
    U=A.toarray()
    assert np.max(abs(U@x-b))<1.e-10
    v=g.ravel()
    r=v-U.T@np.linalg.lstsq(U.T,v,rcond=None)[0]
    scale=np.linalg.norm(r)
    if scale<1.e-7:raise AssertionError(scale)
    h=2.e-4/np.max(abs(r/x))
    def value(z):
        t=z.reshape(-1,k);t=t/t.sum(axis=1,keepdims=True)
        a=(z[:,None]*np.tile(t,(k,1))).reshape(-1,k*k)
        return reward(a,W).sum()
    assert abs(value(x)-(x.reshape(n,k*k).sum(1)@reward(J,W)))<1.e-11
    err=abs((value(x+h*r)-value(x-h*r))/(2*h*scale**2)-1)
    assert err<1.e-4
    return scale,err
def deletion(T,m,s):
    # Recurrent context distribution s, arbitrary stochastic rows.
    n,k=T.shape
    assert n==k**m and m>=1 and np.all(T>=0)
    np.testing.assert_allclose(T.sum(axis=1),1.)
    adj=np.zeros((n,n));target=(np.arange(n)[:,None]*k+np.arange(k))%n
    for i in range(n):adj[i,target[i]]=T[i]
    np.testing.assert_allclose(s@adj,s,atol=1.e-10)
    a=np.flatnonzero((T.min(1)>0)&(s>1.e-10))
    if not len(a):raise ValueError('no open state')
    # Include only states able to reach an open state with positive flow.
    mask=np.isin(np.arange(n),a)
    for _ in range(n):mask|=(adj@mask.astype(float)>0)&(s>1.e-10)
    b=np.flatnonzero(mask & ~np.isin(np.arange(n),a))
    hit=np.zeros((n,len(a)));hit[a]=np.eye(len(a))
    hit[b]=np.linalg.solve(np.eye(len(b))-adj[np.ix_(b,b)],adj[np.ix_(b,a)])
    before=(T[:,:,None]*T[target]).reshape(n,-1)
    np.testing.assert_allclose(s[a]@adj[a]@hit,s[a],atol=1.e-10)
    after=(T[a,:,None]*(hit[target[a]]@T[a])).reshape(len(a),-1)
    assert min(after.ravel())>0
    q0=s@reward(before);q1=s[a]@reward(after)
    assert q1>q0+1.e-10
    return q0,q1
def examples():
    rng=np.random.default_rng(366)
    for k,m in [(2,1),(2,2),(2,3),(2,4),(3,1),(3,2),(4,1)]:
        for i in range(16):
            q=rng.dirichlet(np.full(k,4.))
            T=rng.dirichlet(np.full(k,4.),size=k**m)
            if i%2==0:T[i%len(T)]=q
            v,e=gradient_test(T,q,m)
            T[0,0]=0.;T[0]/=T[0].sum()
            s=word_law(T,m,m)
            a,b=deletion(T,m,s)
            yield dict(k=k,m=m,i=i,gradient_norm=v,err=e,before=a,after=b)
def bounds():
    for p,L,mm in [([.5,.5],2,4),([1/3,2/3],2,8),([.25,.75],2,8),
                ([.1,.9],2,8),([.01,.99],2,6),([.5,.25,.25],2,4),
                ([.1,.3,.6],2,4),([1/3,2/3],3,7),([.1,.9],3,7)]:
        r=markov(p,L)
        lo=min(1.,r['chain']);hi=1.
        for m in range(mm+1):
            z,x=stationary_problem(p,L,m)
            hi=min(hi,z['upper']);lo=min(1.,max(lo,z['extension']))
            assert hi+1.e-7>=lo
            yield dict(p=r['p'],iid=r['iid'],first_order=r['chain'],lower=lo,ceiling=hi,width=hi-lo,**z)
def run():
    out=ROOT/'results/S366';out.mkdir(exist_ok=True)
    t=pd.DataFrame(examples());t.to_csv(out/'obstruction.csv',index=False)
    print(len(t),t.err.max(),min(t.after-t.before),flush=True)
    s=pd.DataFrame(bounds());s.to_csv(out/'capacity.csv',index=False)
    print(s.groupby(['p','L']).tail(1)[['p','L','m','iid','first_order','lower','ceiling','width','min_prob']].to_string(index=False))
if __name__=='__main__':run()
