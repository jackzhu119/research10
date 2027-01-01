"""Audit prior device-output history in a repeated-prompt experiment.

Targets are used for constructing a donor bank, defining the prompt split
and matched deletion audits only. Device outputs are downstream of older
measurements. A no-waveform comparator may still use brain-derived data.
"""
from collections import Counter
from itertools import permutations
import numpy as np
from evidence_rotation import split_max


def exact(t,k,minlen=3):
    a=np.asarray(t)
    if (not isinstance(k,(int,np.integer))or k<2 or a.ndim!=1 or len(a)<minlen
        or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=k):
        raise ValueError('Expected valid zero-based key sequence')
    return tuple(map(int,a))


def windows(files,k):
    out=[]
    for f in files:
        a=exact(f,k,4)
        out.extend((a[j-3:j],a[j])for j in range(3,len(a)))
    return out


class Bank:
    def __init__(self,k,entries):
        self.k=k
        self.n=np.zeros(k,int)
        self.tab={}
        for x,y in entries:
            q=exact(x,k)
            if len(q)!=3 or not isinstance(y,(int,np.integer)) or not 0<=y<k:
                raise ValueError('Expected three keys before each donor label')
            self.n[y]+=1
            if q not in self.tab:self.tab[q]=np.zeros(k,int)
            self.tab[q][y]+=1
        if not self.n.sum():raise ValueError('Donor examples required')
        self.mode=split_max(self.n)

    def freq(self,x):
        q=exact(x,self.k)
        if len(q)!=3:raise ValueError('Only last three outputs may be used')
        return self.tab.get(q,np.zeros_like(self.n))

    def forecast(self,x):
        t=self.freq(x)
        return split_max(t)if t.any()else self.mode.copy()

    def previous(self,x):
        t=self.freq(x)
        return dict(mode=self.mode.copy(),prior=self.forecast(x),
                    reordered=np.mean([self.forecast(q)for q in permutations(x)],axis=0),
                    supported=int(t.any()),support=int(t.sum()))

    def constrained(self,x,now):
        t=self.freq(x)
        a=np.asarray(now)
        if a.shape!=(self.k,)or a.dtype.kind not in 'iuf'or not np.isfinite(a).all():
            raise ValueError('Supply one finite score for each key')
        allowed=t==t.max()
        p=np.zeros_like(a,dtype=float)
        p[allowed]=split_max(a[allowed])
        return p

    def matched(self,x,same,y):
        """Analytic integration over every possible same-key replacement.

        An offline contrast conditional on y. Never pass this result off as
        a forecast fitted without knowledge of the test target.
        """
        q=exact(x,self.k);u=exact(same,self.k)
        if (len(u)!=3 or not isinstance(y,(int,np.integer))or
            not 0<=y<self.k or self.n[y]==0):raise ValueError('Missing matching context or key')
        t=self.freq(q);n=self.n[y]
        r=int(q==u)
        ans=np.zeros(self.k)
        for remove,m in [(1,t[y]),(0,n-t[y])]:
            if not m:continue
            w=t.copy();w[y]+=r-remove
            assert w.min()>=0
            ans+=m*(split_max(w)if w.any()else self.mode)
        return ans/n


def split_prompts(files):
    groups=Counter(files)
    for a in groups:
        yield a,groups[a],[f for f in files if f!=a]
