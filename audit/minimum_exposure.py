"""S706. Construct and verify a sharp exposure floor for complete rounds.
All allocations are based exclusively on counts and declared block IDs.
"""
import sys
from pathlib import Path
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
import moabb_native as bn
import matched_design as past
import grenoble as fr
from first_order import BASE,ROOT,tab
from typing_packets import digest
from rotation_decomposition import save
from round_balance import balanced,fixed,intact,assign,deviation,stable_floor
from safe_epochs import allocate
from repeated_slots import keys,lookup,order
from count_ledger import pairs,rate
from temporal_folds import contact

OUT=BASE/'s706plans'
F=5
ALL=tuple(bn.sessions())+tuple((g,i,0)for g,i in fr.sessions())
STABLE=tuple(key for key in ALL if key[0]!='dry')


def check():
    bn.confirm()
    assert past.seal(past.DRAW)==pd.read_csv(ROOT/'results/S689/seal.csv').iloc[0].to_dict()
    fr.verify(fr.NATIVE,693,'epochs');fr.verify(fr.SPLITS,694,'plans')


def name(job):return OUT/('%s-%02d-%d.npz'%job)


def record(job):
    g,i,s=job
    if g in fr.SETS:
        a=fr.record(fr.NATIVE,g,i,skip=['x'])
        a.update(n=12,k=2,run=np.zeros(len(a['y']),int),width=fr.WIDTH)
        a['prior']=fr.record(fr.SPLITS,g,i)['fold'][:,2,:]
    else:
        with np.load(bn.path(bn.NATIVE,*job))as v:
            a={k:v[k].item()if v[k].ndim==0 else v[k]for k in v if k!='x'}
        span=a['n']*a['R']
        a['block']=np.arange(len(a['y']))//span
        a['prior']=np.repeat(past.load(*job)['block'],span,axis=1)
    assert a['prior'].shape==(32,len(a['block']))
    return a


def block_view(r):
    n=r['n']
    v=r['block'].reshape(-1,n)
    assert (v==v[:,:1]).all()
    b=v[:,0]
    assert b[0]==0 and set(np.diff(b))<={0,1}
    return b,tuple(map(int,np.bincount(b)))


@lru_cache(None)
def independent(sorted_lengths):
    """CP-SAT count by length and bin, independently from the item DP."""
    from ortools.sat.python import cp_model
    w=Counter(sorted_lengths)
    H=sum(sorted_lengths);h=balanced(H,F)
    # A feasible equal-size integer partition simultaneously attains the
    # two elementary lower bounds (zero and nearest integral size gap).
    # Verify its full integer witness, not merely a floating solver status.
    from scipy.optimize import milp,Bounds,LinearConstraint
    count=np.array(list(w.values()));weight=np.array(list(w))
    n=len(weight)
    left=np.tile(np.eye(n),(1,F))
    right=np.kron(np.eye(F),weight)
    z=milp(np.zeros(F*n),integrality=np.ones(F*n),bounds=Bounds(0,np.tile(count,F)),
           constraints=[LinearConstraint(left,count,count),LinearConstraint(right,h,h)],
           options=dict(mip_rel_gap=0))
    if z.success:
        assignment=np.rint(z.x.reshape(F,n)).astype(int)
        assert (assignment>=0).all()
        np.testing.assert_array_equal(assignment.sum(0),count)
        np.testing.assert_array_equal(assignment@weight,h)
        return 0,int(deviation(h)*F)
    # For irregular cases where neither bound may be achievable, solve both
    # complete integer programs. Do not infer infeasibility from a timeout.
    results=[]
    for mode in ('partial','whole'):
        m=cp_model.CpModel()
        rows={l:[m.new_int_var(0,num,f'w{l}b{j}')for j in range(F)]for l,num in w.items()}
        for l,num in w.items():
            t=sum(rows[l])
            m.add(t<=num if mode=='partial'else t==num)
        bins=[sum(l*a[k]for l,a in rows.items())for k in range(F)]
        # Capacities are nonincreasing. Bin loads can be sorted without loss.
        for a,b in zip(bins,bins[1:]):m.add(a>=b)
        if mode=='partial':
            for k,a in enumerate(bins):m.add(a<=h[k])
            m.maximize(sum(bins))
        else:
            m.add(bins[-1]>=1)
            d=m.new_int_var(0,H*F,'max_deviation')
            m.add(d>=F*bins[0]-H);m.add(d>=H-F*bins[-1])
            m.minimize(d)
        solver=cp_model.CpSolver()
        solver.parameters.num_search_workers=1;solver.parameters.random_seed=706
        if solver.solve(m)!=cp_model.OPTIMAL:raise ArithmeticError('Independent solver did not certify optimum')
        val=int(round(solver.objective_value))
        assert val==solver.objective_value==round(solver.best_objective_bound)
        results.append(H-val if mode=='partial'else val)
    return tuple(results)


def check_keys(r,fold):
    b,c,y=r['block'],r['code'],r['y']
    n,k=r['n'],r['k']
    assert (np.sort(c.reshape(-1,n))==np.arange(n)).all()
    assert (y.reshape(-1,n).sum(1)==k).all()
    u=keys(b,c)
    freq=np.bincount(u);target=np.bincount(u,weights=y)
    stable=((target==0)|(target==freq)).all()
    levels=[];covered=[]
    for j in range(F):
        mask=fold==j
        a,d,t=lookup(np.where(mask,-1,y),u,n,k)
        levels.append(rate(pairs(y[mask],order(a,d),np.zeros(mask.sum(),int))))
        covered.append(int((t>0).sum()))
    return np.array(covered),np.array(levels),stable


def assignment(job):
    g,i,s=job
    r=record(job)
    b,lengths=block_view(r)
    n=r['n'];H=len(b);h=balanced(H,F)
    minimal=fixed(lengths,h,706)
    grouped=intact(lengths,F,706)
    p=assign(b,minimal);q=assign(b,grouped)
    lpt=allocate(b,F,706)
    a=independent(tuple(sorted(lengths)))
    assert a==(minimal.exposed,grouped.gap*F)
    def gap(f):return float(deviation(np.bincount(f,minlength=F)))
    assert gap(q)<=gap(lpt)
    flags={}
    for mode,z in [('equal',p),('intact',q),('lpt',lpt)]:
        f=np.repeat(z,n)
        touch,_=contact(r['run'],r['tick'],f,int(r['width']))
        covered,auc,stable=check_keys(r,f)
        flags[mode+'_contacts']=int((touch>0).sum())
        if mode=='equal':
            assert np.array_equal(np.bincount(z),h)
            assert covered.sum()==minimal.exposed*n
            if g!='dry':
                assert stable and len(set(lengths))==1
                expected=[stable_floor(lengths[0],t)for t in h]
                np.testing.assert_array_equal(covered,[int(v[0]*h[j]*n)for j,v in enumerate(expected)])
                np.testing.assert_allclose(auc,[float(v[1])for v in expected],rtol=0,atol=1.e-14)
            flags.update(lookup=auc.mean(),stable=int(stable))
        else:
            assert not covered.any()and (auc==.5).all()
    old=[]
    for previous in r['prior']:
        v=previous[::n]
        assert np.array_equal(previous,np.repeat(v,n))
        assert np.all(v[1:][np.diff(b)==0]==v[:-1][np.diff(b)==0])
        touch,_=contact(r['run'],r['tick'],previous,int(r['width']))
        old.append([gap(v),int((touch>0).sum())])
    save(name(job),length=lengths,balanced=p,intact=q,largest=lpt,
         check=np.array(a),old=np.array(old),n=n,k=r['k'])
    return dict(dataset=g,scope='primary'if (g!='dry'or fr.main_cohort(g,i))else'extra',
        person=i,n=n,rounds=H,events=H*n,blocks=len(lengths),fewest=min(lengths),
        most=max(lengths),avoidable=int(minimal.exposed==0),
        forced_rounds=minimal.exposed,forced_rows=minimal.exposed*n,
        forced_fraction=minimal.exposed/H,forced_blocks=len(minimal.split),
        original_gap=gap(p),safe_gap=gap(q),lpt_gap=gap(lpt),lpt_improved=int(gap(q)<gap(lpt)),
        prior_gap=np.mean([a[0]for a in old]),prior_contacts=sum(a[1]for a in old),
        gap_widened=int(gap(q)>gap(p)),**flags)


def main():
    check()
    sys.path.insert(0,str(ROOT/'tests'))
    from test_round_balance import exhaustive
    n,c,w=exhaustive()
    with ProcessPoolExecutor(4)as pool:raw=pd.DataFrame(pool.map(assignment,ALL))
    raw.to_csv(OUT/'design.csv',index=False,float_format='%.17g')
    assert len(raw)==151 and len(STABLE)==88
    g=raw.groupby(['dataset','scope','n'])
    a=g.agg(people=('person','nunique'),sessions=('person','size'),
            events=('events','sum'),rounds=('rounds','sum'),no_exposure_feasible=('avoidable','sum'),
            unavoidable_rounds=('forced_rounds','sum'),unavoidable_rows=('forced_rows','sum'),
            mean_exposure=('forced_fraction','mean'),minmax_additional_gap=('gap_widened','sum'),
            smallest_size_gap=('original_gap','mean'),safe_gap=('safe_gap','mean'),
            largest_first_gap=('lpt_gap','mean'),improved_lpt=('lpt_improved','sum'),
            prior_gap=('prior_gap','mean'),balanced_contact=('equal_contacts','sum'),
            safe_contact=('intact_contacts','sum'),lpt_contact=('lpt_contacts','sum'),
            previous_contact=('prior_contacts','sum'),actual_lookup=('lookup','mean'),
            stable_sessions=('stable','sum')).reset_index()
    tab(706,'design',a)
    tab(706,'checks',[dict(shapes=n,capacities=c,minimax=w,records=len(raw),independent_optima=2*len(raw),
             historical_plans=32*len(raw))])
    tab(706,'plans',[digest([name(k)for k in ALL])])
    print(a.to_string(index=False))


if __name__=='__main__':main()
