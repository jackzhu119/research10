"""S717 single differential channel choice: no tuning, all physical pairs."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import sys,hashlib
import numpy as np,pandas as pd
from forward_design import (NREP,NF,ALL,ARMS,ROSTER,NAMES,BASE,ROOT,DIR,save,tab,digest,
       path,table,verify,verify_inputs,identity,inputs,native)
import grenoble as fr
from panel_native import catalog,masks
from temporal_folds import contact
from flash_lda import moments,head,margin
from count_ledger import Ledger,pairs,rate
from repeated_slots import combined,order

WORK=BASE/'s717pair';PLAN=WORK/'plan';VOTE=WORK/'utility';CHOICE=WORK/'choice';ASSESS=WORK/'assessment'
GIP=('pc','vr')
JOBS=ALL+tuple((g,i,1)for g in GIP for i in range(2,22))
PANELS=tuple(ROSTER)+GIP
names8='FZ CZ CP1 CP2 P3 PZ PO4 O1'.split()
names16='Fp1 Fp2 FC5 Fz FC6 T7 Cz T8 P7 P3 Pz P4 P8 O1 Oz O2'.split()
TAGS=('event','priority','matched','standardized','command')
TOL=1.e-12
SCHEMES=('event','command','matched','standardized','expose_one','expose_all','uniform','donor_mode','donor_mean')
DRAWS=('average','first')


def seal(folder):return [dict(dataset=g,**digest([path(t,folder)for t in JOBS if t[0]==g]))for g in PANELS]


def check(folder):
    assert seal(folder)==pd.read_csv(ROOT/f'results/S717/{folder.name}_seal.csv').to_dict('records')


def names(job):
    g,i,v=job
    if g in NAMES:
        a=[entry[3]for entry in native.read_source(NAMES[g],i)]
        assert a and all(a[0]==t for t in a)
        return tuple(s.upper()for s in a[0])
    if g in GIP:return tuple(s.upper()for s in names16)
    if g=='Lee':return ('CZ','P3','PZ','P4')
    return tuple(names8)


def reduce_bins(x):
    assert x.ndim==3 and x.shape[-1]>=77
    cut=(np.arange(13)*128+19)//20
    assert cut[-1]==77
    z=np.stack([x[:,:,a:b].mean(-1)for a,b in zip(cut,cut[1:])],axis=2)
    return z-z.mean(2,keepdims=True)


def extra(job):
    g,i,v=job
    obj=fr.record(fr.NATIVE,g,i)
    b=obj['block'];y=obj['y'].astype(int);cut=b<6
    np.testing.assert_array_equal(b,np.repeat(np.arange(12),60))
    assert (y.reshape(-1,12).sum(1)==2).all()
    assert not contact(np.zeros(len(cut),int),obj['tick'],cut.astype(int),fr.WIDTH)[1]
    assert obj['x'].shape==(720,16,128)
    return 12,2,5,obj['x'][cut],y[cut],np.zeros(cut.sum(),int),obj['x'][~cut],y[~cut]


def load(job):
    g=job[0]
    a=extra(job)if g in GIP else inputs(job)
    if g not in GIP:
        with np.load(path(job))as d:assert identity(a)==d['fingerprint'].item()
    n,k,R,x,y,r,b,t=a
    if g in GIP or g in NAMES:
        x,b=map(reduce_bins,(x,b))
    assert x.shape[2]==b.shape[2]==12 and x.shape[1]==b.shape[1]
    assert np.isfinite(x).all()and np.isfinite(b).all()
    return n,k,R,x,y,r,b,t


def setup(job):
    g,i,v=job
    z=load(job)
    n,k,R,x,y,r,b,t=z
    order=names(job)
    assert len(order)==x.shape[1]==len(set(order))
    if g in GIP:
        # The same paired plan within each display, cyclic whole commands
        # followed by within-run round and role-specific reassignment.
        f=np.zeros((NREP,3,len(y)),np.int8)
        for j in range(NREP):
            rng=np.random.default_rng([717,i,v,j])
            group=rng.permutation(np.arange(6)%5)
            f[j,2]=np.repeat(group,n*R)
            f[j,1]=np.repeat(rng.permutation(np.repeat(group,R)),n)
            for h in (0,1):
                m=y==h;f[j,0,m]=rng.permutation(f[j,2,m])
    else:
        with np.load(path(job))as h:f=h['fold']
    assert f.shape==(NREP,3,len(y))
    within=[];between=[]
    for event,rounds,cmd in f:
        assert (cmd.reshape(-1,n*R)==cmd[::n*R,None]).all()
        for h in (0,1):
            np.testing.assert_array_equal(np.bincount(event[y==h]),np.bincount(cmd[y==h]))
        ledger=Ledger(y,event,np.arange(len(y))//n,n,k)
        summary=ledger.evaluate(np.zeros_like(y))
        within.append(summary['within_pairs']);between.append(summary['between_pairs'])
    if not min(within)or not min(between):raise ArithmeticError('Missing matched support')
    edges=list(combinations(range(len(order)),2))
    save(path(job,PLAN),fold=f,sites=order,pairs=edges,token=identity(z))
    return dict(dataset=g,sites=' '.join(order),histories=1,people=i,candidates=len(edges),
        calibration=len(y),future=len(t),commands=len(t)//(n*R),supported=NREP,
        min_within=min(within),min_between=min(between),copies=len(edges)*NREP*NF*2)


def prepare():
    verify_inputs();verify()
    fr.verify(fr.NATIVE,693,'epochs')
    catalog(BASE)
    with ProcessPoolExecutor(4)as p:r=pd.DataFrame(p.map(setup,JOBS))
    assert r.groupby('dataset').sites.nunique().max()==1
    s=r.groupby(['dataset','sites']).agg({k:('min'if k.startswith('min')else'first'if k=='candidates'else'nunique'if k=='people'else'sum')
          for k in r.columns if k not in ('dataset','sites')}).reset_index()
    assert len(r)==256 and int(s.people.sum())-20==184
    tab(717,'panels',s)
    tab(717,'plan_seal',seal(PLAN))
    print(s[['dataset','people','histories','candidates','copies','commands']].to_string(index=False))


def locked(job):
    z=load(job)
    with np.load(path(job,PLAN))as a:
        assert a['token'].item()==identity(z)
        tags=a['sites']
        assert len(tags)==z[3].shape[1]
        return z,a['fold'],a['pairs']


def auc(y,s):
    return rate(pairs(y,s,np.zeros(len(y),int)))


def fit(x,y,train):
    return head(moments(x[train],y[train]))


def study(job):
    state,f,ps=locked(job)
    n,k,R,x,y,r,_,_=state
    trials=np.arange(len(y))//n
    leg=[Ledger(y,q[0],trials,n,k)for q in f]
    ranks=[order(l.r,l.r+l.s)for l in leg]
    result=np.empty((NREP,len(ps),len(TAGS)))
    checks=0;refits=0
    for idx,(p,q)in enumerate(ps):
        raw=x[:,p]-x[:,q]
        def cross(split):
            nonlocal refits
            pred=np.empty(len(y),float)
            value=[]
            for j in range(NF):
                held=split==j
                model=fit(raw,y,~held);refits+=1
                pred[held]=margin(model,raw[held])
                if j==0:
                    neg=fit(-raw,y,~held)
                    np.testing.assert_allclose(margin(neg,-raw[held]),pred[held],atol=1.e-10,rtol=1.e-10)
                value.append(auc(y[held],pred[held]))
            return pred,np.mean(value)
        for t,(event,_,group)in enumerate(f):
            v,original=cross(event)
            _,whole=cross(group)
            a=leg[t].evaluate(v)
            z=combined(ranks[t],v)
            b=leg[t].evaluate(z)
            for h in ('between','within'):
                for prop in ('pairs','wins','ties'):
                    assert a[h+'_'+prop]==b[h+'_'+prop]
                    checks+=1
            aug=np.mean([auc(y[event==j],z[event==j])for j in range(NF)])
            assert a['status']=='supported'
            result[t,idx]=original,aug,a['matched'],a['estimate'],whole
    assert np.isfinite(result).all()and result.min()>=0 and result.max()<=1
    save(path(job,VOTE),scores=result,columns=TAGS,pairs=ps)
    return dict(dataset=job[0],histories=1,original_fits=refits,sign_checks=refits//5,integer_checks=checks)


def scores():
    check(PLAN)
    jobs=sorted(JOBS,key=lambda j:(j[0]in ['Matrix','pc','vr'],j[0]),reverse=True)
    with ProcessPoolExecutor(4)as p:r=pd.DataFrame(p.map(study,jobs))
    t=r.groupby('dataset').sum().reset_index()
    assert t.original_fits.sum()==pd.read_csv(ROOT/'results/S717/panels.csv').copies.sum()
    tab(717,'training',t)
    tab(717,'utility_seal',seal(VOTE))
    print(t.sum(numeric_only=True).to_dict())


def weights(z):
    a=z>=np.max(z,axis=-1,keepdims=True)-TOL
    return a/a.sum(axis=-1,keepdims=True)


def select():
    check(PLAN);check(VOTE)
    stats=[]
    for group in PANELS:
        jobs=[t for t in JOBS if t[0]==group]
        person=np.array([j[1]for j in jobs])
        src=[]
        for job in jobs:
            with np.load(path(job,VOTE))as f:
                assert list(f['columns'])==list(TAGS)
                src.append(f['scores'])
        src=np.stack(src)
        saved=[]
        for z in (src.mean(1),src[:,0]):
            a,b,m,d,g=z.transpose(2,0,1)
            indiv=weights(g)
            mode=[];other=[]
            for p in person:
                donors=np.unique(person[person!=p])
                assert p not in donors
                mode.append(weights(np.stack([indiv[person==q].mean(0)for q in donors]).mean(0)))
                other.append(weights(np.stack([g[person==q].mean(0)for q in donors]).mean(0)))
            eye=np.eye(a.shape[1],dtype=bool)
            one=weights(np.where(eye[None],b[:,None,:],a[:,None,:])).mean(1)
            average=np.ones_like(a)/a.shape[1]
            policies=np.stack([weights(a),indiv,weights(m),weights(d),one,weights(b),average,mode,other],axis=1)
            np.testing.assert_allclose(policies.sum(-1),1.,atol=1.e-14,rtol=0)
            saved.append(policies)
        prefs=np.stack(saved,axis=1)
        for j,job in enumerate(jobs):
            save(path(job,CHOICE),policy=prefs[j],scheme=SCHEMES,draws=DRAWS)
        for k,scheme in enumerate(SCHEMES):
            w=prefs[:,0,k]
            if scheme in ('uniform','expose_one'):continue
            stats.append(dict(dataset=group,method=scheme,records=len(person),
               candidates=w.shape[1],distinct=int(((w>0).sum(0)>0).sum()),
               most_frequent_share=w.mean(0).max(),tie=int((w.max(1)<1).sum())))
    tab(717,'preferences',stats)
    tab(717,'choice_seal',seal(CHOICE))
    print('preferences',len(stats))


if __name__=='__main__':
    {'prepare':prepare,'fit':scores,'select':select}[sys.argv[1]]()
