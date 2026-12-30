"""S689. Frozen run x role matched controls and distinct whole-command banks."""
from collections import Counter
from itertools import combinations
from fractions import Fraction
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from command_cv import allocation,expectation,shuffle_control
from moabb_source import ROOT,BASE,path,sessions,tab,FIT,PLAN,KINDS,ARMS,SETS
from moabb_native import record
from official_p300 import checked
from temporal_folds import contact
from typing_packets import digest
from rotation_decomposition import save

DRAW=BASE/'s689draw'
REPS=32
EXACT=(6,10)


def enumerate_marginals(n):
    """Independent unordered partitions: 15 or 945, not (5!) more copies."""
    def split(vals):
        if not vals:
            yield []
        else:
            for t in vals[1:]:
                for b in split([a for a in vals[1:]if a!=t]):
                    yield [(vals[0],t)]+b
    if n==10:partitions=list(split(list(range(n))))
    elif n==6:
        partitions=[[t]+[(z,)for z in range(n)if z not in t]for t in combinations(range(n),2)]
    else:raise ValueError()
    assert len(partitions)==(945 if n==10 else 15)
    frequency=Counter(t for p in partitions for t in p)
    for v in partitions:assert sorted([u for t in v for u in t])==list(range(n))
    weights={}
    for h,a,b in expectation(n):
        assert a==Fraction(frequency[h],len(partitions)*5)
        assert b==Fraction(frequency[h]*len(h),len(partitions)*n)
        weights[h]=(float(a),float(b))
    assert set(weights)==set(frequency)
    return weights


def design(g,i,s):
    r=record(g,i,s);u=len(r['target']);n=r['n'];R=r['R'];N=n*R
    y=r['y'];run=r['run'];c=np.arange(len(y))//N
    assert u in (6,10,35)
    exact=enumerate_marginals(u)if u in EXACT else {}
    banks=set(exact)
    rows=[];seeds=[];hits=[]
    for j in range(REPS):
        s0,s1=map(int,np.random.SeedSequence([689,list(SETS).index(g),i,s,j]).generate_state(2))
        b=allocation(c,s0)
        a=shuffle_control(y,run,b,s1)
        ref=GroupKFold(n_splits=5,shuffle=True,random_state=s0)
        for k,(_,te)in enumerate(ref.split(c,y,c)):
            np.testing.assert_array_equal(te,np.flatnonzero(b==k))
            assert not np.intersect1d(c[b==k],c[b!=k]).size
            for v in np.unique(run):
                np.testing.assert_array_equal(np.bincount(y[(run==v)&(b==k)]),
                                              np.bincount(y[(run==v)&(a==k)]))
            banks.add(tuple(map(int,np.unique(c[b==k]))))
        assert np.all(b.reshape(u,N)==b.reshape(u,N)[:,:1])
        assert not contact(run,r['tick'],b,r['width'])[1]
        count,_=contact(run,r['tick'],a,r['width'])
        hits.append(int((count>0).sum()))
        seeds.append([s0,s1]);rows.append([a,b[::N]])
    banks=sorted(banks)
    masks=np.array([[v in q for v in range(u)]for q in banks],dtype=bool)
    weights=np.array([exact.get(k,[0.,0.])for k in banks])
    if exact:np.testing.assert_allclose(weights.sum(0),1,atol=1e-13,rtol=0)
    ev,blk=[np.stack(u).astype('i1')for u in zip(*rows)]
    assert len(np.unique(ev,axis=0))==REPS
    save(path(DRAW,g,i,s),block=blk,event=ev,banks=masks,seeds=seeds,weights=weights)
    return dict(dataset=g,mode=n,sessions=1,commands=u,events=len(y),draws=REPS,
       held_subsets=len(banks),mixed_folds=REPS*5,refits=len(KINDS)*(REPS*5+len(banks)),
       same_size=5*REPS,crossed=sum(hits),exact=int(bool(exact)))


def seal(folder):return digest([path(folder,*v)for v in sessions()])


def confirm():
    checked()
    assert seal(DRAW)==pd.read_csv(ROOT/'results/S689/seal.csv').iloc[0].to_dict()


def load(g,i,s):
    with np.load(path(DRAW,g,i,s))as z:return dict(z)


def main():
    checked()
    a=pd.DataFrame([design(*v)for v in sessions()])
    t=a.groupby(['dataset','mode']).sum().reset_index()
    print(t.to_string(index=False))
    tab(689,'design',t)
    tab(689,'seal',[seal(DRAW)])
    confirm()


if __name__=='__main__':main()
