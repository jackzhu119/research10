"""S547/8. Build allocation weights without accessing any decoder scores."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from first_order import BASE,ROOT,tab
from appliance_eeg import collect
from zheng_forecast import check,load
from retained_alternatives import support
from multi_omission import OUT as PRUNING
from reciprocal_mass import plan,interval_capacity
from typing_packets import digest
from rotation_decomposition import save

OUT={i:BASE/f's{i}out'for i in (547,548)}


def validate():
    rng=np.random.default_rng(547)
    rows=[]
    for mode in ['arbitrary','interval']:
        for h in range(240):
            n=int(rng.integers(2,18));m=int(rng.integers(3,18))
            s=rng.integers(m,size=n)
            if mode=='interval':
                r=int(rng.integers(m))
                a=np.abs(s[:,None]-np.arange(m))>r
            else:
                a=rng.random((n,m))<rng.random()
            a[np.arange(n),s]=False
            mass,info=plan(s,a)
            matrix=a[:,s]
            i,j=np.nonzero(np.triu(matrix&matrix.T,1))
            if len(i):
                M=np.zeros((n,len(i)))
                M[i,np.arange(len(i))]=1;M[j,np.arange(len(i))]=1
                p=linprog(np.full(len(i),-2.),A_ub=M,b_ub=np.ones(n))
                assert p.success
                result=-p.fun
            else:result=0
            err=abs(info['retained']-result)
            if mode=='interval':
                expected,q=interval_capacity(np.bincount(s,minlength=m),r)
                assert expected==info['retained']
            assert err<1.e-9
            rows.append(dict(method=mode,vertices=n,comparisons=len(i),error=err))
    v=pd.DataFrame(rows)
    tab(547,'proof',v.groupby('method').agg(cases=('vertices','size'),total_vertices=('vertices','sum'),
         edges=('comparisons','sum'),largest_error=('error','max')).reset_index())


def won(k):
    branch='pilot'if k==4 else 'held'
    rows=support(k)
    y=np.array([q for _,q,_ in rows])
    t=np.array([j for j,_,_ in rows])
    a=np.stack([np.isin(np.arange(21),v)&(np.arange(21)!=q)for _,q,v in rows])
    np.testing.assert_array_equal(a,np.abs(y[:,None]-np.arange(21))>3)
    record=dict(target=y,stream=t,possible=a)
    checks=[]
    for scheme,group in [('person',np.zeros_like(t)),('half',t//20)]:
        full=np.empty_like(a,dtype=float)
        for v in np.unique(group):
            use=group==v
            mass,info=plan(y[use],a[use])
            c=np.bincount(y[use],minlength=21)
            opt,w=interval_capacity(c,3)
            assert opt==info['retained']
            full[use]=mass
            checks.append(dict(task='won',part=branch,person=k,group=int(v),scheme=scheme,**info,
                 fixed_pairs=sum(2*min(c[l],c[l+4])for l in (7,8,9)),active_rows=(mass.sum(1)>0).sum(),
                 witness_left=-1 if w is None else w[0],witness_right=-1 if w is None else w[1]))
        record[scheme]=full
    save(OUT[547]/'weights'/f'{k:03d}.npz',**record)
    return checks


def appliances():
    rows=[]
    for name in ['DL','EL','TV','BS']:
        d=collect(name,['digits','order','cue','person'],'s379features')
        n=6 if name=='BS'else 4
        first=np.take_along_axis(d.digits,np.argsort(d.order,axis=1),axis=1)[:,:n]
        np.testing.assert_array_equal(np.sort(first,axis=1),np.broadcast_to(np.arange(1,n+1),first.shape))
        hit=first==d.cue[:,None]
        assert np.all(hit.sum(1)==1)
        for p in np.unique(d.person):
            take=d.person==p
            y=hit[take].argmax(1);v=~hit[take]
            weights,info=plan(y,v)
            assert info['retained']==interval_capacity(np.bincount(y,minlength=n),0)[0]
            save(OUT[548]/'weights'/f'{name}{p:03d}.npz',target=y,weights=weights)
            rows.append(dict(task=name,person=p,day=0,**info,active_rows=(weights.sum(1)>0).sum()))
    return rows


def zheng(job):
    p,files=job
    checks=[];allrows={}
    for h in range(2):
        a=files[h*3:h*3+3]
        d=load(a)
        y=d['y']
        use=[]
        for k in a:
            with np.load(PRUNING/'keys'/f'{k:03d}.npz')as z:
                keep=np.zeros(1400,bool);keep[z['pruned']]=True
                use.append(keep.reshape(14,100))
        cut=np.concatenate(use)
        assert cut[y].all()
        g,t=np.nonzero(y)
        allrows['target'+str(h)]=t;allrows['stream'+str(h)]=g
        for name,m in [('whole',~y),('pruned',cut&~y)]:
            allowed=m[g]
            x,info=plan(t,allowed)
            allrows[name+str(h)]=x
            checks.append(dict(task=name,person=p,day=h,**info,active_rows=(x.sum(1)>0).sum()))
    save(OUT[548]/'weights'/f'zheng{p:03d}.npz',**allrows)
    return checks


def run():
    validate()
    u=pd.DataFrame([v for p in range(1,56)for v in won(p)])
    u.to_csv(OUT[547]/'certificates.csv',index=False)
    tab(547,'capacity',u.groupby(['part','scheme']).agg(people=('person','nunique'),strata=('group','size'),
           rows=('total','sum'),fixed=('fixed_pairs','sum'),optimal=('retained','sum'),active=('active_rows','sum'),
           left=('left','sum'),neighbors=('neighbors','sum')).reset_index())
    panel=check()
    assert digest(list((PRUNING/'keys').glob('*.npz')))==pd.read_csv(ROOT/'results/S545/inputs.csv').iloc[0].to_dict()
    jobs=[(p,h.file.to_numpy())for p,h in panel.groupby('person')]
    z=appliances()
    for r in jobs:z.extend(zheng(r))
    b=pd.DataFrame(z)
    b.to_csv(OUT[548]/'certificates.csv',index=False)
    tab(548,'capacity',b.groupby('task').agg(people=('person','nunique'),strata=('day','size'),rows=('total','sum'),
              optimal=('retained','sum'),active=('active_rows','sum'),left=('left','sum'),neighbors=('neighbors','sum')).reset_index())
    for tag,path in OUT.items():
        h=digest(list((path/'weights').glob('*.npz')))
        tab(tag,'seal',[h]);print(h)


if __name__=='__main__':run()
