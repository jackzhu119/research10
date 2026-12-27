"""S501. Exact design comparisons on native panel sizes. No replayed waveforms."""
from itertools import combinations_with_replacement
from math import lcm
import numpy as np
import pandas as pd
from first_order import BASE,tab
from reciprocal_auc import audit
from balance_panels import appliance,brainform
from balanced_roles import equal_counts,evaluate,command,grid,risk,direct,verify_prefix
from arabic_prompts import table,recover
from prompt_calibration import REPEATS,ACQ,PEOPLE,DATA as CAL


def enumeration():
    rows=[]
    for r,c in [(2,2),(2,3),(3,2),(2,4),(3,3)]:
        for n in range(1,r*c+1):
            a=np.array(list(combinations_with_replacement(range(r*c),n)))
            count=np.stack([(a==j).sum(1)for j in range(r*c)],axis=1)
            cube=count.reshape(-1,r,c)
            rows_cols=np.column_stack([cube.sum(1),cube.sum(2)])
            def best(v,m):
                k=v.shape[1]
                g=sum(abs(v[:,i]-v[:,j])for i in range(k)for j in range(i))
                return .5+g.min()/(2*n*m*(k-m))
            checks=[best(count,1),best(rows_cols,2),count.max(axis=1).min()/n]
            expected=evaluate(n,r,c)
            y=np.array([expected[k]for k in ['command_max_auc','event_max_auc','max_top1']])
            rows.append(dict(r=r,c=c,n=n,arrangements=len(a),largest_error=np.max(abs(y-checks))))
    if max(t['largest_error']for t in rows)>1.e-13:raise ValueError('integer minimum')
    tab(501,'enumeration',rows)


def exact(events,r,c):
    """Independent pair-matrix construction used on protocol sizes."""
    n=len(events)
    E=[];C=[];A=[];B=[]
    for i,j in events:
        y=np.arange(r)==i;z=np.arange(c)==j
        def packet(p):return p,np.arange(len(p)),{}
        E.append(packet(np.r_[y,z]))
        C.append(packet(np.arange(r*c)==i*c+j))
        A.append(packet(y));B.append(packet(z))
    ceiling=evaluate(n,r,c,events=events)
    for v,k in [(E,'event'),(C,'command'),(A,'row'),(B,'column')]:
        u=audit(v)
        assert u['acyclic'] and abs(u['maximum']-ceiling[k+'_max_auc'])<1.e-13
    return ceiling


def tasks():
    q=table()
    templates=[a for (t,a)in q.values()if a.max()==11]
    for s in (2,3,4):
        labels=[recover(templates[0],a)for (p,session),(t,a)in q.items()if session==s and a.max()==1]
        for j in range(14):
            pairs=np.array([[b[j,1]-6,b[j,0]-1]for b in labels])
            yield 'Kabbara','session'+str(s),6,5,pairs
    store={}
    for who in PEOPLE:
        with np.load(CAL/f'test-{who:02d}.npz')as z:
            store[who]={(c,r):z[f'{c}_{r}_cues']for c in ACQ for r in REPEATS}
    for c in ACQ:
        for r in REPEATS:
            for j in range(5):
                y=np.array([store[p][c,r][j]for p in PEOPLE])
                yield 'Noble','montage_x_repeat',6,6,np.column_stack([y//6,y%6])


def panel_design():
    rng=np.random.default_rng(501)
    data=[];tested={}
    for study,group,r,c,x in tasks():
        for step,n in [('recorded',len(x)),('same_n',len(x)),('one_family_cycle',lcm(r,c)),('one_cell_cycle',r*c)]:
            alloc=x if step=='recorded'else grid(r,c,n,rng)
            key=(r,c,n,step)
            info=exact(alloc,r,c)if key not in tested else evaluate(n,r,c,events=alloc)
            if step!='recorded':
                ref=evaluate(n,r,c)
                for k,v in ref.items():
                    if abs(info[k]-v)>1e-13:raise ValueError('prefix')
            tested[key]=info
            data.append(dict(task=study,group=group,design=step,r=r,c=c,n=n,**info))
    df=pd.DataFrame(data)
    keys=['task','group','design','r','c','n']
    g=df.groupby(keys)
    summary=g.mean()
    summary['strata']=g.size()
    tab(501,'keyboard',summary.reset_index())


def direct_design():
    rng=np.random.default_rng(501)
    rows=[]
    for fn in [appliance,brainform]:
        for tag,role,unit,run,pack in fn():
            y=np.array([x[np.flatnonzero(b).item()]for b,x,_ in pack])
            k=len(pack[0][0]);n=len(y)
            assert all(np.array_equal(np.sort(x),np.arange(k))for b,x,_ in pack)
            for name,u in [('recorded',y),('same_n',direct(k,n,rng)),('one_cycle',direct(k,k,rng))]:
                f=np.bincount(u,minlength=k)
                m=command(f,len(u))
                if name!='recorded':np.testing.assert_equal(np.sort(f),np.sort(equal_counts(k,len(u))))
                p=audit([(np.arange(k)==t,np.arange(k),{})for t in u])
                assert abs(m['command_max_auc']-p['maximum'])<1.e-12
                rows.append(dict(task=tag,condition=name,k=k,n=len(u),**m))
    r=pd.DataFrame(rows)
    data=[]
    for (t,h,k),v in r.groupby(['task','condition','k']):
        data.append(dict(task=t,condition=h,k=k,people=len(v),replications=int(v.n.sum()),min_rep=v.n.min(),
            max_rep=v.n.max(),**v[['command_max_auc','command_retained','max_top1']].mean().to_dict()))
    tab(501,'direct',data)
    print(pd.DataFrame(data).round(4).to_string(index=False))


def tests():
    n=0
    entries=[]
    for r in range(2,13):
        for c in range(2,13):
            p=verify_prefix(r,c)
            f=evaluate(r*c,r,c)
            expect=.5+abs(r-c)/(4*(r+c-2))
            assert abs(f['event_max_auc']-expect)<1.e-13
            assert f['command_max_auc']==f['within_family_max_auc']==.5
            n+=p;entries.append(dict(r=r,c=c,prefixes=p,period=lcm(r,c),complete=r*c,minimum_event=expect))
    print('all prefixes',n)
    tab(501,'prefix',entries)


if __name__=='__main__':
    enumeration();tests();panel_design();direct_design()
