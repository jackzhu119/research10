"""S681. Conditional check of the analytic count-prior projection.
Locked S602 scores, no coefficient tuning, no relabeling of a held command
as a prospective trial. Results of S670/S672 are separate reused checks.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from odds_advance import (ALL,NEW,PRE,board_check,ROOT,BASE,load_file,key,
    members,benchmark,tab,digest)
from odds_plans import OUT,confirm
import transport_splits as transport
from prior_readout import update
from count_ledger import Ledger,pairs,rate

READ=BASE/'s681read'
METRICS=['known_fraction','quota','raw','hard','updated','gain','ambiguous_increment']
DIAG=['plain','omit','matched','estimate','reverse_omit','raw_pooled']


def meanauc(y,f,x):
    """Average per-fold AUC; pool only where pair counts are identical."""
    p=np.bincount(f[y==1]);q=np.bincount(f[y==0])
    w=p*q
    assert len(w)==5 and min(w)>0
    if min(w)==max(w):return rate(pairs(y,x,f))
    a=0.
    for d in np.unique(w):
        h=w[f]==d
        a+=rate(pairs(y[h],x[h],f[h]))*sum(w==d)
    return float(a/5.)


def read(y,x,n,k,f,check=False):
    a=Ledger(y,f,np.arange(len(y))//n,n,k)
    assert not ((a.r==0)&(y==1)).any()and not ((a.s==0)&(y==0)).any()
    new=update(x,a.r,a.s)
    hard=np.where(a.certain,new,x)
    d={'quota':a.q,'raw':x,'hard':hard,'updated':new}
    v={b:meanauc(y,f,s)for b,s in d.items()}
    r=a.evaluate(new)
    clean=a.evaluate(x)
    if check:
        for b,s in d.items():np.testing.assert_allclose(v[b],benchmark.auc(y,f,s),atol=2e-14,rtol=0)
        # Independent direct reference: disclose all test counts for verification only.
        rep=np.arange(len(y))//n
        for j in range(5):
            m=f==j
            for l,z in [(1,a.r),(0,a.s)]:
                np.testing.assert_array_equal(z[m],np.bincount(rep[m&(y==l)],minlength=len(y)//n)[rep[m]])
    for part in ('within','between'):
        for t in ('pairs','wins','ties'):
            assert r[part+'_'+t]==clean[part+'_'+t]
    u=~a.certain
    rev=new[u]-np.log(a.r[u]/a.s[u])
    reverse=rate(pairs(y[u],rev,f[u]))
    np.testing.assert_allclose(reverse,clean['omit'],rtol=0,atol=1e-14,equal_nan=True)
    return dict(**v,known_fraction=a.certain.mean(),forced=a.certain.sum(),gain=v['updated']-v['raw'],
          ambiguous_increment=v['updated']-v['hard'],supported=int(r['status']=='supported'),
          **{t:r[t]for t in DIAG[:4]},reverse_omit=reverse,raw_pooled=clean['plain'],
          matched_pairs=r['within_pairs']+r['between_pairs'],all_pairs=r['plain_pairs'],
          fold_key=hashlib.sha256(f.astype('i1').tobytes()).hexdigest())


def repeated(g,i,y):
    for r in range(256):
        seed=int(np.random.SeedSequence([681,NEW[g],i,r]).generate_state(1)[0])
        z=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
        f=np.full(len(y),-1,dtype=int)
        for j,(_,test)in enumerate(z.split(y,y)):f[test]=j
        assert f.min()==0
        yield r,seed,f


def job(args):
    g,i,h=args
    target=load_file(key(PRE,g,i))
    y,x,n,k,_,_=members(g,i,h)
    if g in NEW:
        with np.load(key(OUT,g,i))as a:folds=dict(a)
    elif g=='yagan':folds={'event':benchmark.splits(i)['event']}
    else:folds={'event':transport.splits(g,i)['event']}
    rows=[]
    def score(m,r,f,seed,check):
        v=read(y,x,int(n),int(k),f,check)
        if m=='group':
            assert not v['forced']and v['quota']==.5 and v['gain']==v['ambiguous_increment']==0.
        rows.append(dict(panel=g,person=i,plan=m,repeat=r,seed=seed,**v,
                    **{'expected_'+a:target[a]for a in METRICS}))
    for m,f in folds.items():score(m,-1,f,670,True)
    if g in NEW:
        for r,seed,f in repeated(g,i,y):score('repeat',r,f,seed,r==0)
    f=READ/f'{g}_{i:03d}.csv'
    pd.DataFrame(rows).to_csv(f,index=False,float_format='%.17g')
    return pd.DataFrame(rows)


def paired(z):
    x=z[z.panel=='matrix'].set_index(['person','plan','repeat']).sort_index()
    y=z[z.panel=='geo'].set_index(['person','plan','repeat']).sort_index()
    np.testing.assert_array_equal(x.index,y.index)
    out=[]
    for k in ['event','group','repeat']:
        a=x.xs(k,level='plan');b=y.xs(k,level='plan')
        for j in ['fold_key','quota','forced','matched_pairs','all_pairs','seed','expected_quota']:
            np.testing.assert_array_equal(a[j],b[j])
        t=(a[METRICS]-b[METRICS]).groupby(level='person').mean()
        out.append(dict(plan=k,pairs=len(t),plans=len(a),different_partitions=0,**t.mean().to_dict(),
                   raw_positive=int((t.raw>0).sum()),raw_zero=int((t.raw==0).sum()),
                   updated_positive=int((t.updated>0).sum()),updated_zero=int((t.updated==0).sum())))
    tab(681,'paired',out)


def main():
    confirm()
    h=board_check()
    benchmark.verify_splits()
    transport.verify()
    READ.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:
        z=pd.concat(list(pool.map(job,[(g,i,h if g in NEW else None)for g,i in ALL])),ignore_index=True)
    assert len(z)==137+36+36*256
    fresh=z[z.plan=='repeat']
    assert fresh.groupby(['panel','person']).fold_key.nunique().eq(256).all()
    paired(z)
    main=[];changes=[];diagnostic=[]
    for (g,t),r in z.groupby(['panel','plan']):
        assert r.groupby('person').size().eq(256 if t=='repeat'else 1).all()
        base=dict(panel=g,plan=t,people=r.person.nunique(),plans=len(r))
        main.append(dict(**base,**r[METRICS].mean().to_dict()))
        # Diagnostic vs full fixed score. Pooled unweighted pairs may differ from mean fold AUC.
        for a in DIAG:
            diff=r[a]-r.expected_raw
            diagnostic.append(dict(**base,method=a,missing=int(diff.isna().sum()),insufficient=int((1-r.supported).sum()),
                        mean=r[a].mean(),target=r.expected_raw.mean(),signed=diff.mean(),mae=abs(diff).mean(),
                        kept_fraction=(r.matched_pairs/r.all_pairs).mean()))
        if t=='group':continue
        for j in METRICS:
            b=r[j]-r['expected_'+j]
            means=b.groupby(r.person).mean()
            changes.append(dict(**base,metric=j,expected=r['expected_'+j].mean(),observed=r[j].mean(),
                 signed=means.mean(),person_mean_mae=abs(means).mean(),single_plan_mae=abs(b).mean(),
                 worst_person_mean=abs(means).max(),single_plan_sd=b.std()))
    for row in main:
        g=row['panel']
        if g in NEW:continue
        if g=='yagan':
            ref=pd.read_csv(ROOT/'results/S670/summary.csv').query('mode=="event" and access=="known"').iloc[0]
        else:
            ref=pd.read_csv(ROOT/'results/S672/reference.csv').query('panel==@g and plan=="event"').iloc[0]
        for j,a in [('quota','observed'),('raw','fixed'),('hard','joint'),('known_fraction','fraction')]:
            np.testing.assert_allclose(row[j],ref[a],atol=1e-12,rtol=0)
    tab(681,'levels',main);tab(681,'residuals',changes)
    tab(681,'diagnostic',diagnostic)
    tab(681,'ledger',[digest(list(READ.glob('*.csv')))])
    print(pd.DataFrame(main).round(5).to_string(index=False))


if __name__=='__main__':main()
