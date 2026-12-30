"""S651. Check positioning certificates independently. No EEG or fitted scores."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from position_plan import assign,check_plan,counts,minimum
from counter_schedule import observed,evaluate
from phase_balance import DEST,ROOT,BASE,tab,save,reference,digest
from ortools.sat.python import cp_model

STORE=BASE/'s651schedule'
GRIDS=[(2,4,2),(3,3,3),(4,2,3),(3,4,2),(4,3,3),(5,2,3)]


def grid(dim):
    n,m,k=dim
    # Independent enumeration of all n*m strings. No use of flow bounds.
    x=np.arange(k**(n*m),dtype='i8')
    u=np.empty((len(x),n*m),dtype='i1')
    for t in range(n*m):
        x,u[:,t]=np.divmod(x,k)
    u=u.reshape(-1,n,m)
    table=np.stack([(u==j).sum(1,dtype='i1')for j in range(k)],axis=2)
    equal=np.ptp(table,axis=1).max(1)<=1
    lookup=table.max(2).sum(1)
    _,ix,inv=np.unique(np.sort(u,axis=2).reshape(len(u),-1),axis=0,return_index=True,return_inverse=True)
    inv=inv.ravel()
    raw=np.full(len(ix),n*m+1)
    joint=raw.copy()
    np.minimum.at(raw,inv,lookup)
    np.minimum.at(joint,inv[equal],lookup[equal])
    assert np.all(joint<=n*m)and np.all(joint>=raw)
    # Permuting people leaves both optima unchanged. Verify all inventories,
    # including different people with the very same quota table.
    hits=0;both=0
    for j,q in enumerate(ix):
        a=u[q].astype(int)
        r=minimum(a)
        assert raw[j]==r['global_hits']and joint[j]==r['balanced_hits']
        for flag,expect in [(False,raw[j]),(True,joint[j])]:
            b=assign(a,[651,n,m,k,j],balanced=flag)
            assert np.array_equal(np.sort(a,axis=1),np.sort(b,axis=1))
            cnt=np.stack([(b==l).sum(0)for l in range(k)])
            assert cnt.max(0).sum()==expect
            if flag:assert np.ptp(cnt,axis=1).max()<=1
        hits+=1
        both+=int(joint[j]==raw[j])
    return dict(people=n,slots=m,options=k,schedules=len(u),inventories=len(ix),
                certified=hits,common_minimum=both,different_minimum=hits-both,
                balanced_nonoptimal=int((lookup[equal]>joint[inv[equal]]).sum()),
                equitable_schedules=int(equal.sum()),max_gap=int((joint-raw).max()))


def run_small():
    with ProcessPoolExecutor(3)as pool:
        rows=[]
        for row in pool.map(grid,GRIDS):
            print(row,flush=True);rows.append(row)
    tab(651,'small',rows)


def lower(a,goal,equitable):
    """Independent Boolean assignment model for beating the proposed minimum.
    Start with the relaxation ignoring personal counts. Infeasibility there
    is stronger than infeasibility of the actual instance. Otherwise add
    each person's inventory explicitly. Neither uses a two-capacity split.
    """
    n,L=a.shape[:2]
    symbols=[list(map(tuple,row))for row in a.reshape(n,L,-1)]
    totals=Counter(t for row in symbols for t in row)
    k=len(totals)
    m=cp_model.CpModel()
    lim=[m.new_int_var(1,n,'')for _ in range(L)]
    m.add(sum(lim)<goal)
    for j in range(L-1):m.add(lim[j]>=lim[j+1])
    columns=[]
    for label,c in totals.items():
        low=c//L if equitable else 0
        high=(c+L-1)//L if equitable else n
        v=[m.new_int_var(low,high,'')for _ in range(L)]
        m.add(sum(v)==c)
        for j in range(L):m.add(v[j]<=lim[j])
        columns.append(v)
    for j in range(L):m.add(sum(v[j]for v in columns)==n)
    def attempt():
        s=cp_model.CpSolver()
        s.parameters.num_search_workers=1
        s.parameters.random_seed=651
        s.parameters.max_time_in_seconds=40
        status=s.solve(m)
        return s.status_name(status)
    relaxed=attempt()
    if relaxed=='INFEASIBLE':return 'aggregate',relaxed
    people=[]
    for row in symbols:
        d={}
        for label,c in Counter(row).items():
            d[label]=[m.new_bool_var('')for j in range(L)]
            m.add(sum(d[label])==c)
        for j in range(L):
            m.add_exactly_one(vec[j]for vec in d.values())
        people.append(d)
    for label,counts_by_slot in zip(totals,columns):
        for j in range(L):
            m.add(sum(d[label][j]for d in people if label in d)==counts_by_slot[j])
    return 'individual',attempt()


def inputs():
    t=pd.read_csv(ROOT/'results/S649/seal.csv')
    assert len(t)==22
    for s in t.itertuples():
        f=DEST/f'{s.panel}_{s.unit}_{s.phase}.npz'
        assert digest([f])==dict(sha256=s.sha256,size=s.size,files=1)
        with np.load(f,allow_pickle=False)as u:
            a,b=u['items'],u['planned']
        assert a.shape==b.shape and a.shape[:2]==(s.people,s.slots)
        yield s.panel,s.unit,s.phase,a,b
        if s.unit=='run':
            yield s.panel,'pool',0,a.reshape(len(a),-1),None


def compare():
    rows=[];checks=[];receipts=[]
    for i,(panel,kind,phase,x,prior)in enumerate(inputs()):
        n,L=x.shape[:2]
        head=dict(panel=panel,unit=kind,phase=phase,people=n,slots=L,items=n*L)
        y=assign(x,[651,i])
        z=assign(x,[651,i],balanced=False)
        rep=check_plan(x,y)
        unrestricted=observed(z)
        assert counts(z)==rep['global_hits']
        for a,r in zip([x,y,z],[rep['original'],rep['balanced'],unrestricted]):
            np.testing.assert_allclose(reference(a),[r[k]for k in ['information','support','oracle']],rtol=0,atol=1.e-11)
            for original,emitted in zip(x.reshape(n,L,-1),a.reshape(n,L,-1)):
                assert Counter(map(tuple,original))==Counter(map(tuple,emitted))
        assert evaluate(x,y)['balanced']==rep['balanced']
        before=rep['original'];after=rep['balanced']
        if prior is not None:
            h=evaluate(x,prior)
            assert h['balanced']['collisions']==after['collisions']
            assert abs(h['balanced']['information']-after['information'])<1.e-11
            assert counts(prior)>=counts(y)
        path=STORE/f'{panel}_{kind}_{phase}.npz'
        save(path,balanced=y,lookup=z)
        receipts.append(dict(**head,**digest([path])))
        row=dict(**head,prior=before['prior'],observed=before['oracle'],
             S649=counts(prior)/(n*L)if prior is not None else None,
             balanced_hits=counts(y),global_hits=counts(z),
             balanced=after['oracle'],lookup=unrestricted['oracle'],
             gap=(counts(y)-counts(z))/(n*L),balanced_bits=after['information'],
             alternate_bits=unrestricted['information'],balanced_support=after['support'],
             alternate_support=unrestricted['support'])
        rows.append(row)
        for fair,guess in [(False,counts(z)),(True,counts(y))]:
            scope,code=lower(x,guess,fair)
            assert code in ('INFEASIBLE','UNKNOWN')
            checks.append(dict(**head,mode='balanced'if fair else 'lookup',scope=scope,
                               rejected_budget=guess-1,status=code))
        print(panel,kind,phase,counts(y),counts(z),checks[-1]['status'],flush=True)
    tab(651,'seal',receipts)
    tab(651,'direct',rows)
    tab(651,'solver',checks)
    df=pd.DataFrame(rows)
    res=[]
    for panel,sub in df[df.unit=='pool'].groupby('panel'):
        a=df[(df.panel==panel)&(df.unit=='item')]
        assert a['items'].sum()==sub['items'].iloc[0]
        t=pd.read_csv(ROOT/'results/S649/absolute.csv')
        t=t[t.panel==panel].set_index('plan')
        assert abs(t.loc['within_run','oracle']-a.S649.mean())<1e-11
        r=sub.iloc[0]
        assert abs(t.loc['observed','oracle']-r.observed)<1.e-11
        res.append(dict(panel=panel,people=r.people,items=r['items'],observed=r.observed,
          intact=t.loc['intact_runs','oracle'],first_plan=a.S649.mean(),within_phase=a.balanced.mean(),
          free_balanced=r.balanced,free_unrestricted=r.lookup,within_bits=t.loc['within_run','information'],
          free_bits=r.balanced_bits,within_support=t.loc['within_run','support'],free_support=r.balanced_support))
    tab(651,'phases',res)


if __name__=='__main__':dict(grid=run_small,real=compare)[sys.argv[1]]()
