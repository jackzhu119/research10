"""S752 ordinary linear heads with no calibration metadata as features."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import warnings,sys
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import rankdata
from scipy.linalg import solve
from purged_inputs import (ALL,GROUPS,ROSTER,OUT,BASE,ROOT,DRAWS,RULES,tab,save,path,files)
from flash_lda import head,moments,margin

FROZEN=BASE/'s752pred'
HEADS=['oas','unit_oas','unit_diag','unit_logistic']


def normalize(x):
    s=np.sqrt((x*x).mean(1))
    return x/np.where(s==0.,1.,s)[:,None]


def predictions(raw,y,future,extra_check=False):
    assert set(np.unique(y))=={0,1}
    z=margin(head(moments(raw,y)),future)
    x=normalize(raw);u=normalize(future)
    s=moments(x,y)
    a=margin(head(s),u)
    n,v,q=s
    mean=v/n[:,None]
    var=((x-mean[y])**2).mean(0)
    w=np.divide(mean[1]-mean[0],var,out=np.zeros_like(var),where=var>0)
    d=(u-mean.mean(0))@w
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        reg=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000).fit(x,y)
    b=reg.decision_function(u)
    assert np.array_equal(reg.classes_,[0,1])and np.max(reg.n_iter_)<1000
    val=np.stack([z,a,d,b])
    if extra_check:
        # Independently pool class residuals and shrink by sklearn.
        from sklearn.covariance import oas
        for src,dst,ref in [(x,u,a),(raw,future,z)]:
            centers=np.stack([src[y==i].mean(0)for i in [0,1]])
            c,_=oas(src-centers[y],assume_centered=True)
            sl=solve(c,centers[1]-centers[0],assume_a='pos')
            np.testing.assert_allclose((dst-centers.mean(0))@sl,ref,rtol=1.e-7,atol=1.e-6)
        np.testing.assert_allclose(b,u@reg.coef_[0]+reg.intercept_[0],rtol=1.e-12,atol=1.e-12)
        np.testing.assert_allclose(var,np.diag(q-v.T@mean)/n.sum(),rtol=1e-8,atol=1e-11)
    assert np.isfinite(val).all()
    return val,int(reg.n_iter_[0])


def auc(s,y):
    p=int(y.sum());n=int(len(y)-p)
    assert 0<p and 0<n
    r=rankdata(s,method='average',axis=1)
    t=r[:,y==1].sum(1)-p*(p+1)/2
    return t/(p*n)


def splits(job):
    group=ROSTER[job[0]]
    return 1-list(group).index(job[1])%2


def transfer(g,arm):
    refs=[j for j in ALL if j[0]==g and splits(j)!=arm]
    targets=[j for j in ALL if j[0]==g and splits(j)==arm]
    assert not set(t[1]for t in targets)&set(t[1]for t in refs)
    # Pool calibration moments from donors. Check identical channel order.
    stats=[];layout=None
    for job in refs:
        with np.load(path(job,OUT))as q:
            if layout is None:layout=q['sites'].tolist()
            assert layout==q['sites'].tolist()
            x=q['x'].reshape(len(q['y']),-1);y=q['y']
        stats.append(moments(normalize(x),y))
    bank=tuple(sum(v)for v in zip(*stats))
    return head(bank),layout,len(set(t[1]for t in refs)),int(bank[0].sum())


def train(job,pool):
    with np.load(path(job,OUT))as v:
        a=v['x'];y=v['y'];b=v['future']
        f=v['folds'];earlier=v['earlier'];later=v['later']
        sites=v['sites'].tolist()
    x=a.reshape(len(a),-1);u=b.reshape(len(b),-1)
    num=int(f.max())+1
    h=np.empty((DRAWS,2,num,4));steps=[]
    for j,k,t in np.ndindex((DRAWS,2,num)):
        ix=f[j,k]==t
        s,c=predictions(x[~ix],y[~ix],x[ix])
        steps.append(c);h[j,k,t]=auc(s,y[ix])
    v=[*h.mean((0,2))]
    for ix in earlier:
        assert not(ix&later).any()
        s,c=predictions(x[ix],y[ix],x[later])
        steps.append(c);v.append(auc(s,y[later]))
    full,c=predictions(x,y,u,True);steps.append(c)
    model,ch,n,nd=pool
    assert sites==ch
    cross=margin(model,normalize(u))
    assert np.isfinite(cross).all()
    save(path(job,FROZEN),heads=HEADS,plans=RULES,validation=np.stack(v),matched=h,
        full=full,donor=cross,arm=splits(job),references=n,donor_events=nd,steps=steps)
    return dict(panel=job[0],histories=1,personal_fits=len(steps)*4,iter_max=max(steps),
                exposed_decisions=0,held_events=len(u),crosschecks=4)


def main(workers):
    assert files(OUT)==pd.read_csv(ROOT/'results/S752/blind.csv').to_dict('records')[0]
    pools={(g,arm):transfer(g,arm)for g in GROUPS for arm in (0,1)}
    result=[]
    with ProcessPoolExecutor(workers)as pool:
        jobs=[pool.submit(train,j,pools[j[0],splits(j)])for j in ALL]
        for n,t in enumerate(as_completed(jobs)):
            result.append(t.result())
            if (n+1)%10==0:print(n+1,len(jobs),flush=True)
    df=pd.DataFrame(result)
    logs=[]
    for g,t in df.groupby('panel'):
        logs.append(dict(panel=g,histories=len(t),personal_fits=t.personal_fits.sum(),
                    donor_fits=2,highest_step=t.iter_max.max(),held_events=t.held_events.sum(),
                    crosschecks=t.crosschecks.sum()))
    tab(752,'fits',logs);tab(752,'seal',[files(FROZEN)])
    print(pd.DataFrame(logs).to_string(index=False))


if __name__=='__main__':main(int(sys.argv[1]))
