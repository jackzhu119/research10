"""S587. Construct flash schedules without assigning targets.

If 2h flashes each contain h symbols and h^2 symbols each occur twice,
distinct symbol codes are edges of a simple h-regular graph on 2h vertices.
A middle vertex has at most 2h-2d+1 partners at separation >= d when d<=h.
Thus d <= floor((h+1)/2). Taking all circular distances from that d to
h-1, plus the antipodal matching for odd h, gives degree h. This achieves
the bound and identifies every symbol after one sequence. It is a slot
distance bound, not a claim about physiological refractory periods.

For h=6, use the witness below. Five sequences contain 900 pair incidences
among 630 pairs. Some pair occurs together at least twice. Code weights
are ten, hence d_min <= 16. The witness attains 16 and spacing 3 across
the five sequences. It has five pairs that never co-occur. No optimality
claim for the variance of pair counts or for two-to-four prefixes.

Randomize the entire column mapping independently for every new command,
never within the five sequences of a command. Preserve the displayed table
for scoring and log actual onsets. The identity is the device option ID, not
an instruction. Packet boundaries need a separate pause. No targeting or
presentation hardware is controlled by this module.
"""
import argparse,csv
from pathlib import Path
import numpy as np

# Independently checkable. One search route in audit/speller_search.cpp with
# arguments 100000 5872 1 2700, last three rows. Witness verification does
# not depend on the search implementation or platform floating point.
INDEX=(6,4,13,15,28,11,21,9,5,33,20,17,10,18,34,16,30,24,3,32,31,35,27,29,
       12,25,19,22,1,14,0,26,7,2,8,23)
ADVANCE=(0,3,1,4,2)


def one(h):
    if not isinstance(h,(int,np.integer))or h<2:raise ValueError('integer h >= 2')
    r=2*h
    pairs=[(i,(i+d)%r)for d in range((h+1)//2,h)for i in range(r)]
    if h%2:pairs.extend((i,i+h)for i in range(h))
    a=np.zeros((r,h*h),int)
    a[np.asarray(pairs),np.arange(h*h)[:,None]]=1
    return a


def base():
    u=np.roll(one(6),9,axis=0)
    turns=[]
    for k in ADVANCE:
        idx=[INDEX[5*(i//5)+(i+k)%5]for i in range(35)]+[INDEX[35]]
        turns.append(u[:,idx])
    return np.vstack(turns)


def metrics(grid,h):
    v=np.asarray(grid)
    if v.ndim!=2 or v.shape[1]!=h*h or not len(v)or len(v)%(2*h):
        raise ValueError('wrong panel shape')
    if not np.isin(v,[0,1]).all():raise ValueError('binary incidence')
    a=v.astype(np.int64)
    if np.any(a.sum(1)!=h)or np.any(a.reshape(-1,2*h,h*h).sum(1)!=2):
        raise ValueError('unbalanced')
    k=len(a)//(2*h)
    z=(a.T@a)[np.triu_indices(h*h,1)]
    gap=np.concatenate([np.diff(np.flatnonzero(x))for x in a.T])
    threshold=(h+1)//2
    return dict(sequences=k,flashes=len(a),options=h*h,group_size=h,exposures=k*2,
        distinct=len(np.unique(a.T,axis=0)),min_gap=int(gap.min()),
        gap_short=int(sum(gap<threshold)),zero_pairs=int(sum(z==0)),
        one_pairs=int(sum(z==1)),two_pairs=int(sum(z==2)),
        max_shared=int(z.max()),min_distance=int(4*k-2*z.max()))


def verify(grid):
    m=metrics(grid,6)
    if m['sequences']!=5 or m['min_gap']<3 or m['max_shared']>2:
        raise ValueError('requires 5 sequences, gap >=3 and <=2 co-flashes')
    for r in np.split(grid,5):
        if metrics(r,6)['distinct']!=36:raise ValueError('ambiguous single sequence')
    return m


def commands(n,seed=None):
    if not isinstance(n,(int,np.integer)) or n<1:raise ValueError('positive number of commands')
    rng=np.random.default_rng(seed)
    b=base();verify(b)
    for _ in range(n):
        a=b[:,rng.permutation(36)]
        verify(a)
        yield a


def export(path,n,seed=None):
    # Numeric slots use one-based device IDs. Never infer the spelling target.
    with Path(path).open('x',encoding='utf-8',newline='')as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow(['command','sequence','slot']+[f'option_{j}'for j in range(1,7)])
        for i,a in enumerate(commands(n,seed),1):
            for j,row in enumerate(a):
                w.writerow([i,1+j//12,1+j%12,*(1+np.flatnonzero(row))])


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Produce a new offline 36-choice flash schedule')
    p.add_argument('output',type=Path)
    p.add_argument('--commands',type=int,default=1)
    p.add_argument('--seed',type=int,help='For reproducible simulations only. Do not reuse layouts.')
    a=p.parse_args()
    export(a.output,a.commands,a.seed)
    print('saved',a.commands,'validated commands')
