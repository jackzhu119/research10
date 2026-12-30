"""Display the same absolute position scale in both S649 plans.
Post-check after inspecting S649: do not omit the phase index when
interpreting a within-phase information reduction. No new assignment.
"""
from phase_balance import MULTI,where,reference,BASE,ROOT,tab,digest
from counter_schedule import references,observed,within_index
import numpy as np,pandas as pd


def actual(g,r,unit):
    s=pd.read_csv(ROOT/'results/S649/seal.csv')
    row=s[(s.panel==g)&(s.phase==r+1)&(s.unit==unit)].iloc[0]
    f=where(g,r,unit)
    assert digest([f])==row[['files','size','sha256']].to_dict()
    with np.load(f)as z:return z['items'],z['planned']


def check(g):
    x,b=actual(g,-1,'run')
    n,m,w=x.shape
    single=[actual(g,r,'item')for r in range(m)]
    np.testing.assert_array_equal(x,np.stack([u[0]for u in single],1))
    a=np.stack([u[1]for u in single],1)
    np.testing.assert_array_equal(np.sort(a,axis=2),np.sort(x,axis=2))
    # I(symbol; run index) and I(symbol; ordinal within original run).
    run=within_index(x.transpose(0,2,1))
    letter=within_index(x)
    # The integer lower bound for indivisible runs need not be attainable:
    # an individual letter cannot move independently of the rest of a run.
    free=run+np.mean([references(x[:,r,:])['min_information']for r in range(m)])
    linked=letter+np.mean([references(x[:,:,j])['min_information']for j in range(w)])
    rows=[]
    for name,y in [('observed',x),('intact_runs',b),('within_run',a)]:
        z=observed(y.reshape(n,-1))
        expr=within_index(y.transpose(0,2,1))+np.mean([observed(y[:,r,:])['information']for r in range(m)])
        expr2=within_index(y)+np.mean([observed(y[:,:,j])['information']for j in range(w)])
        np.testing.assert_allclose([expr,expr2,reference(y.reshape(n,-1))[0]],z['information'],atol=1.e-11,rtol=0)
        if name=='intact_runs':
            assert z['information']>=linked-1.e-11
            np.testing.assert_allclose(within_index(y),letter,atol=1.e-11,rtol=0)
        if name=='within_run':np.testing.assert_allclose(z['information'],free,atol=1.e-11,rtol=0)
        rows.append(dict(panel=g,plan=name,people=n,runs=m,width=w,**z,
              info_run_index=within_index(y.transpose(0,2,1)),info_inside_index=within_index(y),
              intact_lower=linked,free_in_phase_minimum=free))
    return rows


if __name__=='__main__':
    u=[v for g in MULTI for v in check(g)]
    tab(649,'absolute',u)
    print(pd.DataFrame(u)[['panel','plan','information','oracle','support']].round(6).to_string(index=False))
