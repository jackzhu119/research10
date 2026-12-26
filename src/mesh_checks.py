"""S365. Cross-check compressed two-start design against literal path programs."""
import numpy as np
import pandas as pd
from io import StringIO
import tempfile,subprocess
from measure_source import ROOT
from pair_design import solver,path_law
from pair_baselines import path_set
from assignment_cones import path_problem,masses
from overlap_capacity import reward
from cycle_entropy_checks import brute
from reserved_orders import table
from pair_constraints import diagnostics,matrix

LABELS=['shuffle','single','reserved','viable']
FIELDS=['mesh_type','n','quota','intervals','states','log_paths','log_reserved',
       'feasible','upper','width']+[a+'_'+b for a in LABELS for b in ['pair','single','guess','coverage']]
def series(d,cmd):
    path=d+'/mesh'
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra',str(ROOT/'src/pair_mesh.cpp'),'-o',path],check=True)
    for mode,n,m in cmd:
        v=subprocess.check_output([path,mode,str(n),str(m)],text=True)
        t=pd.read_csv(StringIO(v),names=FIELDS)
        assert np.isfinite(t.iloc[:,1:].to_numpy()).all()
        assert (t.width>=-1.e-9).all()and(t.upper+1.e-8>=t[[x+'_pair'for x in LABELS]].max(1)).all()
        t['analytic']=4*(t.n-1)/t.intervals**2
        t['lower']=np.maximum.reduce([t.upper-t.analytic,t.feasible]+[t[x+'_pair']for x in LABELS])
        yield t
def check_small(t):
    u=t[(t.n<=12)&(t.mesh_type=='inventory')|(t.n<=16)&(t.mesh_type=='tour')]
    cache={};q={}
    for r in u.itertuples():
        n=r.n;k=r.quota;M=r.intervals
        if r.mesh_type=='tour':
            paths=np.array([np.array(x[1:])//2 for x in brute(table(k),2)])
        else:paths=path_set(n,k)
        key=(r.mesh_type,n,k)
        if key not in cache:cache[key]=path_problem(paths)[0]
        h=cache[key]
        assert abs(np.log2(len(paths))-r.log_paths)<1.e-9
        assert abs(h['uniform']-r.shuffle_pair)<1.e-8
        assert r.upper>=h['primal']-1.e-7 and h['upper']>=r.lower-1.e-7
        assert h['slack']<1.e-5
        v=0.
        if r.mesh_type=='inventory':
            if M not in q:q[M]=solver(M)
            s=q[M];a=s(n-k,k);v=abs(a.hi[0]-r.upper)
            assert v<1.e-8
            w=path_law(paths,M,s)
            b=reward((masses(paths,2,2)@w).reshape(-1,4)).sum()
            assert abs(a.lo[0]-b)<1.e-8 and b<=h['upper']+1.e-8
        yield dict(mode=r.mesh_type,n=n,quota=k,M=M,mesh_lower=r.lower,
            mesh_upper=r.upper,conic_lower=h['primal'],conic_upper=h['upper'],
            conic_error=h['slack'],implementation_error=v)
def history_certificate():
    # At least one prefix has a full 4-word menu. Its H is strictly
    # concave on normalized interior masses. For the two depth-1
    # subtrees and the root this forces the first three conditional
    # letters to have the same distribution in *any* optimum with
    # positive value on these terms. Quantify the contradiction with an
    # inventory-only policy by intervals obtained from a dual witness.
    # See separate exact witness in mesh_obstruction.py.
    a=path_set(9,3);r,x=path_problem(a)
    for prefix in [(0,1),(1,0)]:
        h=np.all(a[:,:2]==prefix,axis=1)
        yield dict(prefix='p'+''.join(map(str,prefix)),mass=x[h].sum(),
                  next_one=x[h]@a[h,2]/x[h].sum(),slack=r['slack'])
def run():
    out=ROOT/'results/S365';out.mkdir(exist_ok=True)
    commands=[('inventory',120,k)for k in [32,128,512,2048]]
    commands+=[('tour',r,k)for r in [1,2,3,5,8,10,12]for k in [32,128,512]]
    with tempfile.TemporaryDirectory()as d:
        t=pd.concat(list(series(d,commands)),ignore_index=True)
    c=pd.DataFrame(check_small(t))
    c.to_csv(out/'conic.csv',index=False)
    print(len(c),'conic',c.conic_error.max(),'recursion',c.implementation_error.max(),flush=True)
    i=t[t.mesh_type=='inventory']
    v=t[t.mesh_type=='tour']
    ref=pd.read_csv(ROOT/'results/S360/tours.csv')
    for key,target in [('log_paths','log2_paths'),('shuffle_single','uniform_tour'),
            ('reserved_single','reserved'),('single_single','optimum'),('viable_single','uniform_viable_next')]:
        np.testing.assert_allclose(v[key],v.quota.map(ref.set_index('quota')[target]),atol=1.e-8)
    assert (v.log_paths-v.log_reserved-3).abs().max()<1.e-9
    i.to_csv(out/'inventory.csv',index=False);v.to_csv(out/'tour.csv',index=False)
    print(v[v.intervals==512][['n','reserved_pair','single_pair','shuffle_pair','feasible','upper','width']].round(7).to_string(index=False))
    print(i[(i.intervals==2048)&(i.n.isin([9,40,120]))][['n','quota','shuffle_pair','single_pair','feasible','upper']].round(6).to_string(index=False))
    h=pd.DataFrame(history_certificate());h.to_csv(out/'history.csv',index=False);print(h)
if __name__=='__main__':run()
