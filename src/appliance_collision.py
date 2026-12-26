"""S281 secondary diagnostic. Same named order under fresh proposals.

The independence benchmark is conditional on two histories up to the first
pass and a fixed proposal for each following pass. Initial display may be
arbitrary. If both first passes are the same, the ending symbol b is shared.
For another identical pass ending at c, the conditional probability is
sum_{orders ending at c} q_b(order)^2. Iterating this substochastic kernel
gives an upper bound on unconditional pair collision even if the first pass
is copied. First-pass equality among U/F/R fresh proposals shown separately.
Do not use this as a test of a subsequently selected generator.
"""
import sys
from collections import Counter,defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
import numpy as np
from appliance import ROOT,all_frames,load_records,write_tables
from appliance_shuffle import proposal,push,assess


def kernel(p,repair,steps):
    k=len(next(iter(p)))
    Q=np.zeros((k,k))
    for b in range(k):
        for s,v in push(p,b+1,repair).items():
            Q[b,s[-1]-1]+=v*v
    start=np.zeros(k)
    for s,v in p.items():start[s[-1]-1]+=v*v
    bound=np.linalg.matrix_power(Q,steps-1)@np.ones(k)
    return start@bound,bound.max()


def inspect(data):
    inc=defaultdict(list);all_f=all_frames(data)
    # Identify a single source per training episode. Use native individual
    # TV across subjects and combined DL / EL, not both copies.
    for g in ['DL','EL','TV']:
        for f in all_f[g]:
            if f.eligible and f.phase in (('Q','L') if g=='TV' else ('Q','C')):
                inc[f.digits].append(f)
    cross=defaultdict(list)
    for word,frames in inc.items():
        for a,b in combinations(sorted(frames,key=lambda f:(f.g,f.phase)),2):
            cross[(a.g,a.phase,b.g,b.phase)].append((a,b))
    examples=[];count=0
    for (g,i,h,j),pairs in sorted(cross.items()):
        count+=len(pairs)
        examples.append(dict(group_a=g,phase_a=i,group_b=h,phase_b=j,pairs=len(pairs),
             same_person_id=sum(g==h and a.person==b.person for a,b in pairs),
             different_pairs=len(set((a.person,b.person) for a,b in pairs)),
             cue_equal=sum(a.cue==b.cue for a,b in pairs),
             same_gaps=sum(np.array_equal(np.diff(a.ticks),np.diff(b.ticks)) for a,b in pairs)))
    n=sum(len(w)for w in inc.values())
    comparison=[]
    for d in 'FUR':
        for method in ['swap','reject']:
            p,q=kernel(proposal(4,d),method,10)
            comparison.append(dict(model=d,repair=method,frames=n,pairs=comb(n,2),observed=count,
                expected_fresh=comb(n,2)*p,expected_max_any_first=comb(n,2)*q))
    disc={x.digits for a in all_f.values()for x in a if x.phase=='C'and x.eligible}
    robust=[]
    for g in ['DL','EL','TV']:
        test=[v for v in all_f[g] if v.phase=='Q' and v.eligible and v.digits not in disc
              and not (v.g in ['DL','EL']and v.person==1 and v.trial==1)]
        z=[x for x in test if len(inc[x.digits])==1]
        vals=assess(g,'unique_only',z)[1]
        robust.append(dict(g=g,kept=len(z),omitted=len(test)-len(z),n=len(vals),
            mean_F_over_U=np.mean(list(vals.values())),positive=sum(v>0 for v in vals.values())))
    return dict(shared=examples,fresh=comparison,unique_only=robust)


if __name__=='__main__':
    write_tables(ROOT/'results/S281',inspect(load_records(Path(sys.argv[1])/'s281')))
