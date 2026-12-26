"""S348. Adjacent transitions with explicit balance and repeated cluster refits."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from stats_common import holm
from transition_design import ROOT,BASE,reads,transitions,projection
from clean_support import clean,codes,simple,target
def measures(t,j,lag):
    code=t.Correctness.to_numpy()
    r=t.ReactionTime.to_numpy(float)
    ok=(code==1);noticed=(code<2);valid=ok&(r>0)
    a=j-lag
    allrows=np.ones(len(j),bool)
    yield 'recorded',allrows,ok[j]*1.
    yield 'rt',valid[j]&valid[a],r[j]
    yield 'speed',allrows,np.divide(1000.,r,out=np.zeros_like(r),where=valid)[j]
    if (code>=2).any():
        yield 'malfunction',allrows,1.*~noticed[j]
        yield 'no_malfunction',noticed[j],ok[j]*1.
    if t.flag.any():
        yield 'agreement',allrows,(ok&~t.flag.to_numpy())[j]*1.
def personwise(x,p):
    w=np.zeros(len(x))
    for h in np.unique(p):
        mask=p==h
        z=simple(x[mask])
        if z is None:return None
        w[mask]=z
    return w/len(np.unique(p))
def estimate(x,p,y,w):
    if w is None:return dict(supported=False)
    n=len(y)
    masses=np.bincount(p,weights=w*target(x))
    wc=np.bincount(codes(x),weights=w,minlength=4)
    np.testing.assert_allclose(wc,[1,-1,-1,1],atol=1.e-8)
    signed=w*np.array([1.,-1,-1,1])[codes(x)]
    part=np.bincount(p,weights=w*y)
    return dict(supported=True,estimate=w@y,cost=n*(w@w),abs_mass=abs(w).sum(),
        contrary_mass=np.maximum(0,-signed).sum(),min_loading=masses.min(),max_loading=masses.max(),
        min_contribution=part.min(),max_contribution=part.max(),max_weight=abs(w).max())
def jackknife(x,p,y,b):
    a=[]
    ids=np.unique(p);n=len(ids)
    for h in ids:
        c=p!=h
        w=projection(x[c],3,p[c])[0]
        a.append(w@y[c]if w is not None else np.nan)
    a=np.array(a)
    if not np.isfinite(a).all()or b is None:return dict(identified_refits=np.isfinite(a).sum(),p=1.),a
    se=np.sqrt((n-1)*np.mean((a-a.mean())**2));q=student.ppf(.975,n-1)
    test=2*student.sf(abs(b/se),n-1)if se>0 else 1.
    return dict(identified_refits=len(a),loo_min=a.min(),loo_max=a.max(),se=se,
             lo=b-q*se,hi=b+q*se,p=test),a
def run():
    output=ROOT/'results/S348';output.mkdir(exist_ok=True)
    priv=BASE/'s348out';priv.mkdir(exist_ok=True)
    tests=[];est=[];refits=[];quality=[]
    for name,t in reads():
        if name.startswith('sro'):continue
        r=t.ReactionTime[t.Correctness.eq(1)]
        quality.append(dict(study=name,positives=(r>0).sum(),nonpositive=(r<=0).sum(),min_positive=r[r>0].min(),
            positive_below100=((r>0)&(r<100)).sum(),max_positive=r.max(),agreement_flags=t.flag.sum()))
        for lag in [1,2]:
            x,p,j=transitions(t,lag);cleanrows=clean(x)
            for metric,take,y in measures(t,j,lag):
                v=cleanrows&take
                a,u,b=x[v],p[v],y[v]
                rec=dict(study=name,lag=lag,metric=metric,people=len(np.unique(u)),usable=v.sum())
                assert len(a)==len(b)==len(u) and np.isfinite(b).all()
                rules={'ordinary':personwise(a,u)}
                if name!='picture':
                    for key,d,s in [('M1',3,u),('M2',2,u),('M1_no_offset',3,None)]:
                        rules[key]=projection(a,d,s)[0]
                for key,w in rules.items():
                    z=estimate(a,u,b,w);est.append(dict(**rec,method=key,**z))
                    if key=='M1' and lag==1 and metric in ('recorded','rt'):
                        test,g=jackknife(a,u,b,z.get('estimate'))
                        tests.append(dict(**rec,**z,**test))
                        refits.extend(dict(**rec,drop=k,estimate=v)for k,v in enumerate(g))
    pd.DataFrame(quality).to_csv(output/'quality.csv',index=False)
    pd.DataFrame(refits).to_csv(priv/'refits.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    a=pd.DataFrame(est);q=pd.DataFrame(tests)
    assert len(q)==8
    q['holm_p']=holm(q.p)
    q.to_csv(output/'tests.csv',index=False);a.to_csv(output/'estimates.csv',index=False)
    print(pd.DataFrame(quality).to_string(index=False))
    print(q[['study','metric','estimate','loo_min','loo_max','lo','hi','p','holm_p']].round(6).to_string(index=False))
    print(a[(a.lag==1)&a.metric.isin(['recorded','rt'])].pivot(index=['study','metric'],columns='method',values='estimate').round(5))
if __name__=='__main__':run()
