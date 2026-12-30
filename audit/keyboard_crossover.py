"""S639 matched sibling intervention. Role bits select training rows;
the shrinkage decoder receives only local EEG features and training bits.
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from appliance_eeg import regularized_direction
from keyboard_join import verify,PLAN,files,read,material,VIEW,BASE,ROOT,tab,PILOT,join,save,digest
from keyboard_predict import flashroles,visitmap
from keyboard_windows import GUARD
from rest_compare import assess,holm

OUT=BASE/'s639raw'
COM=BASE/'s639result'


def fit(query,f,donor,folds,features,read_roles,cal,seed):
    """Donor is a reserved full command, independently of evaluation fold."""
    r,w,d=features.shape
    assert donor!=query
    where=np.arange(r*w).reshape(r,w)
    rest=np.arange(r)
    train=(rest!=query)&(rest!=donor)
    held=folds==f
    hidden=where[query,held[query]]
    if len(hidden)==0:return
    ids=where[train[:,None]&~held]
    own=where[query,~held[query]]
    z=where[donor]
    have=read_roles(own)
    donors=read_roles(z)
    rng=np.random.default_rng(seed)
    # Sample only donor rows, without viewing hidden query roles.
    alt=np.empty_like(own)
    for role in (0,1):
        a=rng.permutation(z[donors==role])
        alt[have==role]=a[:np.sum(have==role)]
    np.testing.assert_array_equal(have,read_roles(alt))
    assert len(np.unique(alt))==len(alt)
    assert not np.any(np.isin(hidden,np.r_[own,alt,ids,z]))
    pool=features.reshape(r*w,d)
    common=np.concatenate([cal[0],pool[ids]])
    labels=np.concatenate([cal[1],read_roles(ids),have])
    data=np.empty((len(labels),d),dtype=np.float64)
    data[:len(common)]=common
    pred=[]
    for extra in (own,alt):
        data[len(common):]=pool[extra]
        b=regularized_direction(data,labels)
        pred.append(pool[hidden]@b)
    return hidden,np.stack(pred),len(labels),int(labels.sum()),len(own),int(have.sum())


def run(task):
    s,i,v=task;k=join(s,i,v)
    q=material(VIEW[s],k)
    cal=[q]if s=='eye'else[material(VIEW[s],join(s,i,j))for j in (6,7)]
    a=[u['local'][u['train']]for u in cal]
    d=a[0].shape[-1]
    b=np.concatenate([flashroles(u)for u in cal]).ravel()
    x=np.concatenate(a).reshape(-1,d)
    assert len(x)==len(b) and d==96
    y=read(VIEW[s]/'scoring'/k)['answer']
    t=read(GUARD/'timing'/k)['tick']
    width=600 if s=='eye'else 308
    assert (np.diff(t.ravel())>0).all()and np.all(t[1:,0]-t[:-1,-1]>=width)
    query=q['local'][~q['train']]
    design=q['design'][~q['train']]
    folds=read(PLAN/k)['fold'].reshape(t.shape)
    r,w=t.shape
    assert len(y)==r and r>2 and query.shape==(r,w,d)
    def labels(ids):
        return design[ids//w,ids%w,y[ids//w]]
    z=np.full((2,2,r*w),np.nan)
    overlap=np.empty((r,w),bool)
    meta=[]
    for j in range(r):
        overlap[j]=((abs(t[j,:,None]-t[j])<width)&(folds[j,:,None]!=folds[j])).any(1)
        for f in range(5):
            donors=[(j-1)%r,(j+1)%r]
            for direction,donor in enumerate(donors):
                result=fit(j,f,donor,folds,query,labels,(x,b),[639,int(s=='won'),i,v,j,f,direction])
                if result is None:continue
                hidden,pred,n,p,h,pos=result
                assert np.isnan(z[direction][:,hidden]).all()
                z[direction][:,hidden]=pred
                meta.append([j,f,direction,n,p,h,pos])
    assert np.isfinite(z).all()
    save(OUT/k,score=z.reshape(2,2,r,w),training=np.array(meta),covered=overlap)
    return k


def jobs():
    return [j for s in PILOT for j in files(s)if j[1]!=PILOT[s]]


def integrity(write=False):
    verify()
    rows=[dict(study=s,**digest([OUT/join(*j)for j in jobs()if j[0]==s]))for s in PILOT]
    if write:tab(639,'seal',rows)
    else:assert rows==pd.read_csv(ROOT/'results/S639/seal.csv').to_dict(orient='records')


def forecast(workers):
    verify()
    with ProcessPoolExecutor(workers)as pool:
        for n,k in enumerate(pool.map(run,jobs()),1):
            if n%25==0:print('predicted',n,flush=True)
    integrity(True)


def assess_one(task):
    s,i,v=task;k=join(*task)
    q=material(VIEW[s],k)
    answers=read(VIEW[s]/'scoring'/k)['answer']
    design=q['design'][~q['train']]
    y=design[np.arange(len(answers)),:,answers].astype(bool)
    f=read(PLAN/k)['fold'].reshape(y.shape)
    data=read(OUT/k);z=data['score']
    records=[]
    for j in range(len(answers)):
        yes=np.flatnonzero(y[j]);no=np.flatnonzero(~y[j])
        a,b=np.where(f[j,yes,None]==f[j,no])
        p=yes[a];n=no[b]
        assert len(p)==len(n)
        for d in range(2):
            score=z[d,:,j,:]
            comp=score[:,p]-score[:,n]
            val=(comp>0).astype(float)+.5*(comp==0)
            records.append(dict(study=s,person=i,visit=v,command=j,direction=d,pairs=len(p),
                 own=val[0].sum(),donor=val[1].sum(),fixed=np.sum(val[0]>val[1]),
                 broken=np.sum(val[0]<val[1]),exposed=int(data['covered'][j].sum()),rows=y.shape[1],
                 exact_ties=np.sum(comp==0),fits=int(((data['training'][:,0]==j)&(data['training'][:,2]==d)).sum())))
    return records


def score():
    integrity()
    d=pd.DataFrame([r for task in jobs()for r in assess_one(task)])
    COM.mkdir(exist_ok=True)
    d.to_csv(COM/'pairs.csv',index=False)
    prior=pd.read_csv(ROOT/'results/S637/counts.csv')
    summary=[];direction=[]
    for s,u in d.groupby('study'):
        q=prior[(prior.study==s)&(prior.group=='held')&(prior.access=='native')&(prior.method=='code')].iloc[0]
        assert u.pairs.sum()==2*q.pairs
        for method in ['both','previous','next']:
            v=u if method=='both'else u[u.direction==int(method=='next')]
            m=v.groupby('person').sum(numeric_only=True)
            own=m.own/m.pairs
            donor=m.donor/m.pairs
            row=dict(study=s,comparison=method,sibling=own.mean(),independent=donor.mean(),
                       repaired=int(v.fixed.sum()),damaged=int(v.broken.sum()),ties=int(v.exact_ties.sum()),
                       models=int(2*v.fits.sum()),physical_access=v.exposed.sum()/v.rows.sum(),
                       pairs=int(q.pairs),commands=int(q.rows/(18 if s=='eye'else 180)),
                       **assess((own-donor).to_numpy(),639))
            if method=='both':summary.append(row)
            else:direction.append(row)
    out=pd.DataFrame(summary)
    out['holm']=holm(out.p_sign)
    tab(639,'primary',out);tab(639,'direction',direction)
    print(out.round(7).to_string(index=False))

if __name__=='__main__':
    if sys.argv[1]=='score':score()
    elif sys.argv[1]=='pilot':
        for j in [('eye',1,1),('won',4,8)]:
            print(run(j),flush=True)
    else:forecast(int(sys.argv[1]))
