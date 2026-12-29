"""S632. Check both priority orders twice with distinct solver formulations."""
from functools import lru_cache
import json,sys,numpy as np,pandas as pd
from ortools.sat.python import cp_model
from checker_repair import solve,checker,tally
from partition_repair import slots,edits
from keyboard_repair import inventory,OUT,key,verify
from rotation_decomposition import save
from first_order import BASE,ROOT,tab
from typing_packets import digest

DST=BASE/'s632sol'


def independent(a,timing):
    x,y,t=slots(a)
    model=cp_model.CpModel()
    b=[model.new_int_var(0,5,f'k{i}')for i in range(36)]
    v=[[model.new_bool_var(f'p{i}_{j}')for j in range(6)]for i in range(36)]
    for i in range(36):
        model.add_map_domain(b[i],v[i])
        if y[i]==5 and t[i]!=0:model.add(b[i]!=0)
        for k in range(i):
            if abs(i//6-k//6)+abs(i%6-k%6)==1:
                if x[i]==x[k]or y[i]==y[k]:return None
                model.add(b[i]!=b[k])
    for j in range(6):
        model.add(sum(row[j]for row in v)==6)
        for k in range(6):
            row=np.flatnonzero((x==j)&(y==k))
            if len(row)>1:model.add_all_different([b[i]for i in row])
    e=sum(1-v[i][int(t[i])]for i in range(36))
    move=[];delta=[]
    for i in range(36):
        m=model.new_int_var(0,5,f'm{i}')
        model.add_abs_equality(m,b[i]-int(t[i]))
        move.append(m)
    for c in range(6):
        for j in range(6):
            u=model.new_int_var(0,6,f'm{c}_{j}')
            val=sum(v[i][j]for i in np.flatnonzero(y==c))-int(((y==c)&(t==j)).sum())
            model.add_max_equality(u,[0,val]);delta.append(u)
    objective=181*((37*sum(delta)+e)if timing else (37*e+sum(delta)))+sum(move)
    model.minimize(objective)
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.random_seed=632
    status=solver.solve(model)
    if status==cp_model.INFEASIBLE:return None
    assert status==cp_model.OPTIMAL and abs(solver.objective_value-solver.best_objective_bound)<1e-6
    return round(solver.objective_value)


def design():
    seen=inventory()
    rows=[];dest=[]
    for h,k in enumerate(sorted(seen.index)):
        with np.load(OUT/(k+'.npz'))as q:
            a=q['original']
            assert key(a)==k
            legacy=q['minimum']
        carry=dict(source=a)
        src=tally(a);old=tally(legacy)
        for priority in (False,True):
            label='timing'if priority else 'edits'
            sol=solve(a,priority)
            check=independent(a,priority)
            assert (sol is None)==(check is None)
            row=dict(key=k,priority=label,feasible=int(sol is not None),original_side=src['side_coflashes'],
                     legacy_side=old['side_coflashes'],plain_edits=edits(a,legacy)[0],original_aliases=src['aliased_keys'])
            if sol is not None:
                assert sol.value==sol.lower_bound==check
                rec=verify(a,sol.layout)
                now=tally(sol.layout)
                assert now['side_coflashes']==0 and rec['introduced_adjacent']==0 and now['distinct']==36
                assert rec['changed_keys']>=row['plain_edits']
                row.update(**rec,objective=sol.value,after_side=now['side_coflashes'],
                           aliases=now['aliased_keys'],min_distance=now['minimum_distance'])
                carry[label]=sol.layout
            rows.append(row)
        path=DST/(k+'.npz');save(path,**carry);dest.append(path)
        if h%10==0:print('boards',h+1,flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(DST/'boards.csv',index=False)
    tab(632,'proof',[digest(dest+[DST/'boards.csv'])])
    roll=[]
    for k,m in d.groupby('priority'):
        v=m[m.feasible==1]
        roll.append(dict(priority=k,boards=len(m),feasible=len(v),
                 original_conflicts=m.original_side.sum(),original_affected=(m.original_side>0).sum(),
                 legacy_conflicts=m.legacy_side.sum(),legacy_affected=(m.legacy_side>0).sum(),
                 legacy_changes=v.plain_edits.sum(),changes=v.changed_keys.sum(),
                 max_changes=v.changed_keys.max(),kept_transitions=(v.transition_excess==0).sum(),
                 kept_gaps=(v.lag_histogram_change==0).sum(),after_conflicts=v.after_side.sum(),
                 new_adjacent=v.introduced_adjacent.sum(),aliases=v.aliases.sum(),
                 old_adjacent=v.originally_adjacent.sum(),after_adjacent=v.now_adjacent.sum()))
    tab(632,'design',roll)
    tab(632,'direct',[dict(side=n,**tally(checker(n)))for n in range(4,13)])
    print(pd.DataFrame(roll).to_string(index=False))


if __name__=='__main__':design()
