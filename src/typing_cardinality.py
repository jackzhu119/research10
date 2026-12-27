"""S507. Exact rank-matched controls. These do not have deployment access to the answer."""
from itertools import permutations
from math import comb
import numpy as np
import pandas as pd
from first_order import BASE,tab
from typing_dose import ROT,REGIMES,READY,all_doses,assess,TAGS,data
from appliance_eeg import idx,interval
from rotation_decomposition import save

OUT=BASE/'s507out'


def conditional(rank,ties,K,k):
    """Expected top-one credit, given rank-1 strictly better and ties including the key.
    Pick k-1 distinct negatives uniformly from the other K-1 candidates.
    A random order of equal scores is equivalent to split top-one credit.
    """
    if not(1<=k<=K and ties>=1 and 0<rank<=rank+ties-1<=K):
        raise ValueError('invalid rank, ties or size')
    return sum(comb(K-r,k-1)for r in range(rank,rank+ties))/(ties*comb(K-1,k-1))


def oracle(s,t,k,subset=None):
    if subset is None:subset=np.ones(len(s),bool)
    if not subset[t]:raise ValueError('unsupported')
    x=s[subset]
    return conditional(1+int(sum(x>s[t])),int(sum(x==s[t])),len(x),int(k))


def pairings(y):
    i=np.flatnonzero(y[0]!=y[1])
    if not len(i):raise ValueError('identical')
    a,b=y[:,i]
    p=np.array(list(permutations(range(len(i)))),dtype=np.int16)
    p=p[np.all(a!=b[p],axis=1)]
    assert np.array_equal(p[0],np.arange(len(i)))
    weights=np.array([np.bincount(col,minlength=len(i))/len(p)for col in p.T])
    np.testing.assert_allclose(weights.sum(0),1,rtol=0,atol=1.e-13)
    np.testing.assert_allclose(weights.sum(1),1,rtol=0,atol=1.e-13)
    return p,weights


def pair_scores(w,y):
    """Edge (i,j) scores both choices with actual EEG, exactly once for each orientation."""
    t=np.flatnonzero(y[0]!=y[1])
    a,b=y[:,t]
    u,v=w[:,t]
    z=np.arange(len(t))
    d1=u[z,a][:,None]-u[:,b]
    d2=v[z,b][:,None]-v[:,a]
    return 1+.5*(np.sign(d1)+np.sign(d2.T))


def compare(w,labels,prior,W):
    p=assess(w,labels,prior)
    vocab=(prior>0).any(0)
    sizes=(prior>0).sum(1)
    xs=[]
    for a,t in zip(w,labels):
        for s,y,k in zip(a,t,sizes):
            gap=np.abs(s-s[y])
            if np.any((gap>0)&(gap<=1.e-10)):raise ArithmeticError('check tie convention')
            xs.append([oracle(s,y,len(s)),oracle(s,y,p['size']),oracle(s,y,k),oracle(s,y,k,vocab)])
    full,any_expected,pos_expected,subset_expected=np.mean(xs,0)
    np.testing.assert_allclose(full,p['wave'],rtol=0,atol=1.e-14)
    edge=pair_scores(w,labels)
    fixed=2*(labels.shape[1]-len(W))
    n=labels.size
    observed=(fixed+np.trace(edge))/n
    np.testing.assert_allclose(observed,p['joint'],rtol=0,atol=1.e-14)
    paired=(fixed+(W*edge).sum())/n
    return dict(wave=full,observed_set=p['limited'],observed_position=observed,
        expected_set=any_expected,expected_position=pos_expected,expected_from_vocabulary=subset_expected,
        paired_position=paired,observed_vocabulary_gain=p['vocabulary'],observed_position_gain=p['position'],
        expected_vocabulary_gain=any_expected-full,expected_position_gain=pos_expected-any_expected,
        observed_total=p['boost'],expected_total=pos_expected-full,
        vocabulary_residual=p['limited']-any_expected,increment_residual=p['position']-(pos_expected-any_expected),
        total_residual=observed-pos_expected,within_set_residual=observed-subset_expected,
        pairing_residual=observed-paired),edge


def run():
    OUT.mkdir(exist_ok=True)
    rows=[];reference=None;edges={}
    for tag in TAGS:
        items=data(tag)
        with np.load(READY/(tag+'.npz'))as bank:
            for p in sorted(set(a.person for a in items)):
                j=sorted([i for i,a in enumerate(items)if a.person==p],key=lambda i:items[i].prompt)
                prior=np.eye(36)[np.stack([u.label for u in items if u.person!=p])].mean(0)
                y=np.stack([items[i].label for i in j])
                if reference is None:
                    reference=y
                    pi,W=pairings(y)
                    assert len(pi)==322560
                assert np.array_equal(reference,y)
                for regime in REGIMES:
                    paths=np.stack([all_doses(items[i].mask,bank[f'{i}_{regime}_event'],ROT[tag])for i in j],axis=1)
                    for dose,w in enumerate(paths,1):
                        q,e=compare(w,y,prior,W)
                        rows.append(dict(mode=tag,regime=regime,person=p,dose=dose,**q))
                        edges.setdefault((regime,dose),[]).append(e)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'individual.csv',index=False)
    I=idx('all',[0]*11,seed=507)
    stats=[];ref=[];bank={}
    for (regime,num),t in d.groupby(['regime','dose']):
        person=t.drop(columns=['mode','regime','dose']).groupby('person').mean()
        for k,z in person.items():
            stats.append(dict(regime=regime,dose=num,people=len(z),measure=k,**interval(z.to_numpy(),I)))
        v=np.sum(edges[regime,num],axis=0)
        m=v[np.arange(9),pi].sum(1)
        null=(m+66)/660
        assert np.isclose(null[0],t.observed_position.mean()) and np.isclose(null.mean(),t.paired_position.mean())
        a,b=np.quantile(null,[.025,.975])
        ref.append(dict(regime=regime,dose=num,assignments=len(pi),actual=null[0],average=null.mean(),lo=a,hi=b,
                     share_le=np.mean(m<=m[0]),share_ge=np.mean(m>=m[0])))
        bank[f'{regime}_{num}']=v
    save(OUT/'paired_edges.npz',**bank)
    tab(507,'ranks',stats)
    tab(507,'pairs',ref)
    t=pd.DataFrame(stats)
    print(t[(t.dose==1)&(t.regime=='own_same_mode')].iloc[:,3:].round(6).to_string(index=False))
    print([q for q in ref if q['regime']=='own_same_mode'and q['dose']==1])


if __name__=='__main__':run()
