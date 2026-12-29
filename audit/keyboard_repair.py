"""S627. Stress-test and fix exposure codes before using any target outcome."""
import sys,hashlib,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from keyboard_windows import source_eye,EYE,checked,key_numbers
from partition_repair import slots,edits,repair,obstacles,latin,incidence

OUT=BASE/'s627design'


def layouts():
    # Read only slots from the log. Do not request target, word or role.
    table=source_eye()
    seen={}
    for r in table[table.kind=='events.tsv'].to_dict(orient='records'):
        path=EYE/r['dataset']/r['file']
        checked(path,r)
        q=pd.read_table(path,keep_default_na=False,usecols=['trial','flashed_symbols'])
        v=q[q.flashed_symbols!='n/a']
        a=np.zeros((len(v),36),np.int8)
        for j,l in enumerate(v.flashed_symbols):
            a[j,key_numbers(l.split())]=1
        for x in a.reshape(-1,18,36):
            k=key(x)
            if k not in seen:seen[k]=x
            else:np.testing.assert_array_equal(seen[k],x)
    return seen


def key(a):
    return hashlib.sha256(a.astype('u1').tobytes()).hexdigest()


def coverage(a):
    _,idx,freq=np.unique(a.T,axis=0,return_inverse=True,return_counts=True)
    return freq[idx.ravel()]


def stats(a):
    f=coverage(a)
    iv=a.astype(int)
    inter=iv.T@iv
    pairs=inter[np.triu_indices(inter.shape[0],k=1)]
    distance=int(2*(iv[:,0].sum()-pairs.max()))
    return dict(options=len(f),distinct=len(np.unique(a.T,axis=0)),
                aliased_keys=int((f>1).sum()),worst=int(f.max()),
                pairs=int((f-1).sum()//2),distance=distance,
                ceiling=float(np.mean(1./f)))


def verify_lp(a,sol):
    """Independent direct LP. No flow nodes or reused objective calculations."""
    x,y,z=slots(a);n=len(a)//3;m=n*n
    # x_ik with i a key and k its new final slot, plus positive part slack.
    r=np.repeat(np.arange(m),n)
    c=np.tile(np.arange(n),m)
    size=m*n+m
    aeq=np.zeros((m+n,size))
    ub=np.zeros((m*n+m,size))
    lo=np.bincount(y*n+z,minlength=m)
    bu=np.r_[np.ones(m*n),lo]
    idx=r*n+c
    aeq[r,idx]=1
    aeq[m+c,idx]=1
    ub[(x[r]*n+y[r])*n+c,idx]=1
    ub[m*n+y[r]*n+c,idx]=1
    ub[m*n:,m*n:]=-np.eye(m)
    f0=(z[r]!=c)
    w=m*(n-1)+1
    vec=np.r_[f0*((m+1)*w)+abs(z[r]-c),np.full(m,w)]
    ans=linprog(vec,A_ub=coo_matrix(ub),b_ub=bu,A_eq=coo_matrix(aeq),
                b_eq=np.r_[np.ones(m),n*np.ones(n)],method='highs')
    assert ans.success and abs(ans.fun-sol.objective)<1e-7
    assert np.max(abs(ans.x-np.rint(ans.x)))<1e-7


def verify_fixed(a):
    """All within-second permutations, separately for each fixed row."""
    x,y,z=slots(a);n=len(a)//3
    p=np.array(list(itertools.permutations(range(n))))
    total=movement=0
    for b in range(n):
        t=z[y==b]
        alt=t[p]
        joint=x[y==b]*n+alt
        ok=np.all(np.diff(np.sort(joint,axis=1),axis=1)>0,axis=1)
        if not ok.any():return None
        edits=(alt[ok]!=t).sum(1)
        delta=abs(alt[ok]-t).sum(1)
        total+=int(edits.min());movement+=int(delta[edits==edits.min()].min())
    return total,0,movement


def lag(a):
    x,y,z=slots(a)
    return (len(a)//3)+np.r_[y-x,z-y]


def verify(a,b):
    assert np.array_equal(a[:12],b[:12])
    assert np.array_equal(a.sum(0),b.sum(0)) and np.array_equal(a.sum(1),b.sum(1))
    assert stats(b)['distinct']==36
    changed,transition,movement=edits(a,b)
    assert np.sum(a!=b)==2*changed
    before,after=lag(a),lag(b)
    return dict(changed_keys=changed,transition_excess=transition,movement=movement,
                originally_adjacent=int((before==1).sum()),now_adjacent=int((after==1).sum()),
                introduced_adjacent=int(((after==1)&(before!=1)).sum()),
                shortened=int((after<before).sum()),lengthened=int((after>before).sum()),
                lag_histogram_change=int(abs(np.bincount(before,minlength=12)-
                                                np.bincount(after,minlength=12)).sum()//2))


def design():
    seen=layouts();rows=[];files=[]
    for k,a in seen.items():
        assert np.array_equal(incidence(slots(a),6),a)
        before=stats(a)
        b=repair(a)
        verify_lp(a,b)
        stats_b=verify(a,b.layout)
        exact=verify_fixed(a)
        assert (exact is not None)==b.fixed_feasible==(not obstacles(a))
        assert stats_b['changed_keys']>=36-before['distinct']
        row=dict(board=k,**before,**stats_b,certified=b.min_reduced_cost>=0,
                 fixed_feasible=b.fixed_feasible,meets_count_bound=stats_b['changed_keys']==36-before['distinct'])
        values=dict(original=a,minimum=b.layout)
        if b.fixed_feasible:
            t=repair(a,True)
            assert edits(a,t.layout)==exact
            st=verify(a,t.layout)
            assert st['lag_histogram_change']==0
            assert st['changed_keys']>=stats_b['changed_keys']
            row.update({'fixed_'+c:r for c,r in st.items()})
            values['fixed']=t.layout
        else:
            values['obstacles']=np.array(obstacles(a))
        f=OUT/(k+'.npz')
        save(f,**values)
        files.append(f);rows.append(row)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'metrics.csv',index=False)
    files.append(OUT/'metrics.csv')
    tab(627,'seal',[digest(files)])
    h=[]
    for label,b in [('all',d),('ambiguous',d[d.distinct<36])]:
        h.append(dict(panel=label,layouts=len(b),aliased_keys=b.aliased_keys.sum(),
            possible_keys=b.options.sum(),distinct=b.distinct.sum(),pairs=b.pairs.sum(),
            worst=b.worst.max(),uniform_ceiling=b.ceiling.mean(),changed=b.changed_keys.sum(),
            max_changed=b.changed_keys.max(),all_bounds_met=b.certified.sum(),
            at_trivial_lower_bound=b.meets_count_bound.sum(),
            exact_transition_possible=b.fixed_feasible.sum(),
            min_edit_keeps_transitions=(b.transition_excess==0).sum(),
            new_adjacent=b.introduced_adjacent.sum(),old_adjacent=b.originally_adjacent.sum(),
            after_adjacent=b.now_adjacent.sum(),shorter=b.shortened.sum(),
            fixed_moved=b.fixed_changed_keys.sum(),fixed_new_adjacent=b.fixed_introduced_adjacent.sum()))
    tab(627,'layouts',h)
    tab(627,'multiplicity',d.groupby(['distinct','changed_keys','fixed_feasible']).size().rename('boards').reset_index())
    tab(627,'latin',[stats(latin())])
    print(pd.DataFrame(h).to_string(index=False))


def inventory():
    tables=list(OUT.glob('*.npz'))+[OUT/'metrics.csv']
    assert digest(tables)==pd.read_csv(ROOT/'results/S627/seal.csv').iloc[0].to_dict()
    return pd.read_csv(OUT/'metrics.csv').set_index('board')


if __name__=='__main__':design()
