"""S343. A common background for changing several labels in a finite inventory.

Draw all n labels uniformly without replacement, totals m_c. At a single
response, k visible focal positions have order-sensitive assignments in
a specified set W. Let d_c=max_w count_c(w), D=sum d_c. Apart from the
focal positions there are b visible positions and h=n-b-k hidden slots.
Allow arbitrary dependence of mean response on the visible assignment.

1. Overlap. A common visible background v, counts a_c, permits every w
iff a_c <= m_c-d_c for every c. In particular a common background exists
iff m_c>=d_c and h>=D-k. This is necessary and sufficient. If a target
puts nonzero weight on an unsupported potential mean, two response
tables agreeing everywhere observable can give different targets.

2. Common target. For every allowed b draw v by a uniform ordered sample
of length b from inventory m-d. This is the UNIQUE exchangeable family of
common backgrounds projectively consistent over all 0<=b<=n-D: at
b=n-D the inventory is forced and exchangeability fixes its distribution.
Shorter prefixes are its marginals. This uniqueness assumes the family
is defined up to that maximal b, not just at the measured response.
Its probability for v is prod (m_c-d_c)_{a_c} / (n-D)_b. A contrast
sum_w beta_w Y(v,w) is averaged under this common law. A larger menu W
can change the estimand even when all added coefficients are zero.

3. Score. Write u_c for counts of observed w and z_c=m_c-u_c-a_c for
hidden counts. With zero score outside W, the coefficient of the observed
response is

  beta_w (n)_D/prod (m_c)_{d_c} * prod (z_c)_{d_c-u_c} / (h)_{D-k}.

Take the ratio of target to observed joint probability for v,w, or
complete w with the D-k missing reserve symbols in ordered random hidden
slots, then average the assignment indicator over the slot choices.
This is ordinary design weighting on a specific common target law.
As in S341, the coefficient is forced conditionally on v,w by arbitrary
potential means. Constraining fewer backgrounds or optimizing a different
target can give different answers. Exclusion is necessary to interpret
this as a direct change of the focal labels. The formula also estimates
a randomized joint intervention under hidden dependence if the remaining
slots are conditionally filled at random in each arm. It does not make
the interventions independent or rule out higher-order interactions.

4. For any externally fitted prediction g(v,w), subtract it from observed
responses inside the score and add its exact target contrast integrated
over backgrounds. If its contrast vanishes at each v, the add-back is
zero. No tuning or nonzero-effect assumption is required.
"""
from dataclasses import dataclass
from itertools import product
from math import prod,perm
import numpy as np
from slice_effect import falling

@dataclass(frozen=True)
class Menu:
    totals:tuple
    words:tuple
    reserve:tuple
    @property
    def k(self):return len(self.words[0])
    @property
    def need(self):return sum(self.reserve)-self.k
    @property
    def n(self):return sum(self.totals)
    @classmethod
    def create(cls,totals,words):
        m=tuple(totals);w=tuple(map(tuple,words));C=len(m)
        if not w or not w[0]or not m or any(v<0 or int(v)!=v for v in m):raise ValueError('inventory')
        if len(set(w))!=len(w)or len(set(map(len,w)))!=1:raise ValueError('menu')
        if not all(0<=c<C and int(c)==c for z in w for c in z):raise ValueError('symbol')
        d=tuple(max(z.count(c)for z in w)for c in range(C))
        if any(a>b for a,b in zip(d,m)):raise ValueError('unavailable arm')
        return cls(tuple(map(int,m)),w,d)
    def weights(self,word,z):
        """Map ... by k words and ... by C hidden count arrays to
        the joint probability ratio, not yet multiplied by beta.
        The implementation targets small menus where all factors fit float64.
        Input count arrays must describe realizable assignments.
        """
        word=np.asarray(word);z=np.asarray(z)
        if word.shape[-1]!=self.k or z.shape!=word.shape[:-1]+(len(self.totals),):
            raise ValueError('shapes')
        if np.any(z<0)or np.any(z!=np.floor(z)):raise ValueError('counts')
        if not np.isin(word,range(len(self.totals))).all():raise ValueError('invalid word')
        h=z.sum(-1)
        if np.any(h<self.need):raise ValueError('no common support')
        Z=np.zeros_like(h,dtype=float);D=sum(self.reserve)
        # Python exact integers for the fixed ratio. Intended for modest k.
        a=perm(self.n,D)/prod(perm(m,d)for m,d in zip(self.totals,self.reserve))
        for w in self.words:
            r=np.all(word==w,axis=-1)
            if not r.any():continue
            parts=[falling(z[...,c][r],d-w.count(c))for c,d in enumerate(self.reserve)]
            Z[r]=a*np.prod(parts,axis=0)/falling(h[r],self.need)
        return Z
    def score(self,x,S,L,beta):
        x=np.asarray(x);S=list(S)
        if len(S)!=self.k or L>self.n or len(set(S))!=self.k or not all(0<=j<L for j in S):
            raise ValueError('positions')
        if x.shape[-1]!=self.n:raise ValueError('panels')
        for c,t in enumerate(self.totals):
            if not np.all(np.sum(x==c,-1)==t):raise ValueError('inventory mismatch')
        X=x[...,S]
        B=np.zeros(x.shape[:-1])
        for w,u in beta.items():
            if tuple(w)not in self.words:raise ValueError('outside menu')
            B+=np.all(X==w,axis=-1)*u
        z=np.stack([(x[...,L:]==c).sum(-1)for c in range(len(self.totals))],-1)
        return B*self.weights(X,z)

def full(totals,k):
    return Menu.create(totals,product(range(len(totals)),repeat=k))
